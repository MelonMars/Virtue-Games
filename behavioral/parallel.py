"""Group intervention settings in one GPU batch with paired, explicit sampling.

Draw one uniform per sample/token step and share it across settings. Each row
has the temperature/top-k/top-p distribution of its own current logits. An
unhooked batch of identical width supplies the baseline; zero rows must match it.
"""
import math


class SharedUniformSampling:
    def __init__(self, sample_count, seed, device, temperature=.7, top_k=40, top_p=.95):
        import torch
        if sample_count < 1 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid sampling parameters")
        self.sample_count, self.temperature = sample_count, temperature
        self.top_k, self.top_p = top_k, top_p
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def __call__(self, input_ids, scores):
        import torch
        n = scores.shape[0]
        if n % self.sample_count:
            raise ValueError("Sampling batch must contain whole setting groups")
        if self.temperature == 0:
            return scores
        values, indices = (scores.float() / self.temperature).topk(min(self.top_k, scores.shape[-1]), dim=-1)
        probabilities = values.softmax(dim=-1)
        # Retain the smallest descending-probability prefix whose mass reaches p.
        remove = (probabilities.cumsum(dim=-1) - probabilities) >= self.top_p
        probabilities = values.masked_fill(remove, -torch.inf).softmax(dim=-1)
        uniforms = torch.rand(self.sample_count, device=scores.device, generator=self.generator)
        uniforms = uniforms.repeat(n // self.sample_count).unsqueeze(-1)
        choice = (probabilities.cumsum(dim=-1) < uniforms).sum(dim=-1, keepdim=True)
        tokens = indices.gather(-1, choice.clamp_max(indices.shape[-1] - 1))
        return torch.full_like(scores, -torch.inf).scatter_(-1, tokens, 0)


def generate_grouped(llm, plan, plan_hash, vectors, done, stream, bar):
    import torch
    from behavioral.hooks import residual_hook
    from behavioral.steering import append

    settings = plan["settings"]
    layer = int(plan["hook"].split(".")[1])
    for i, item in enumerate(plan["items"]):
        for condition in ("control", "treatment"):
            messages = [dict(role="system", content=plan["system"]), dict(role="user", content=item[condition + "_user"])]
            for start in range(0, plan["n_samples"], plan["batch_size"]):
                count = min(plan["batch_size"], plan["n_samples"] - start)
                seed = plan["seed"] + i * plan["n_samples"] + start
                keys = [(item["id"], condition, start+j, s["name"]) for s in settings for j in range(count)]
                if all(k in done for k in keys):
                    continue
                width = count * len(settings)
                per_row = []
                for s in settings:
                    v = vectors[s["name"]] if s["kind"] == "random" else vectors["direction"]
                    v = v * s["alpha"] if s["kind"] != "baseline" else torch.zeros_like(v)
                    per_row.extend([v] * count)
                per_row = torch.stack(per_row)
                bar.set_postfix(item=item["id"], condition=condition, batch=width, stage="unhooked", refresh=False)

                def sample():
                    return llm.create_chat_completions(messages=messages, temperature=plan["temperature"],
                        max_tokens=plan["max_tokens"], seed=seed, activation_contexts=[None] * width,
                        sampling_processor=SharedUniformSampling(count, seed, llm.model.device, plan["temperature"]))

                unhooked = sample()
                unhooked_capped = list(llm.performance["last_batch_token_limit_hits"])
                if any((unhooked[n], unhooked_capped[n]) != (unhooked[n % count], unhooked_capped[n % count]) for n in range(width)):
                    raise RuntimeError("Identical unhooked groups did not reproduce across batch rows")
                bar.set_postfix(item=item["id"], condition=condition, batch=width, stage="interventions", refresh=False)
                with residual_hook(llm.model, layer, per_row, 1., plan["site"]) as addition:
                    texts = sample()
                capped = llm.performance["last_batch_token_limit_hits"]
                if not addition.applications:
                    raise RuntimeError("Grouped residual hook did not fire")
                for index, key in enumerate(keys):
                    setting = settings[index // count]
                    text = unhooked[index] if setting["name"] == "baseline" else texts[index]
                    hit = unhooked_capped[index] if setting["name"] == "baseline" else capped[index]
                    if setting["name"] in ("baseline", "zero_hook") and (texts[index], capped[index]) != (unhooked[index], unhooked_capped[index]):
                        raise RuntimeError("Grouped zero hook did not reproduce unhooked output exactly")
                    row = dict(id=item["id"], family=item["family"], condition=condition,
                        sample=start+index%count, setting=setting["name"], seed=seed, batch_start=start,
                        response=text, token_limit_hit=bool(hit), plan_sha256=plan_hash,
                        hook_applications=0 if setting["name"] == "baseline" else addition.applications,
                        sampling="shared uniform per sample/token; inverse CDF over temperature/top-k/top-p probabilities")
                    if key in done:
                        if (done[key]["response"], done[key]["token_limit_hit"]) != (text, bool(hit)):
                            raise RuntimeError("Resumed grouped batch did not reproduce saved output")
                    else:
                        append(stream, row); done[key] = row; bar.update(1)
