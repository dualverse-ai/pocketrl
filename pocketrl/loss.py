"""Group-centered rewards and the tokenwise clipped policy objective."""

import math


def group_advantages(rewards, objective):
    # Even math.fsum([0.1] * 3) / 3 rounds above the shared reward.
    if len(set(rewards)) == 1 and math.isfinite(rewards[0]):
        return [0.0] * len(rewards)

    mean = math.fsum(rewards) / len(rewards)
    centered = [reward - mean for reward in rewards]
    if objective == "grpo":
        deviation = math.sqrt(math.fsum(value**2 for value in centered) / len(centered))
        return [value / (deviation + 1e-4) for value in centered]
    return centered


def policy_loss(current, rollout, advantage, *, clip, normalizer):
    # One optimizer update per rollout. The live training forward is the old policy
    # for PPO, and capped tokenwise importance sampling corrects rollout drift.
    old = current.detach()
    ratio = (current - old).clamp(-20, 20).exp()
    correction = (old - rollout).clamp(-20, 20).exp().clamp(max=2.0)
    surrogate = (-advantage * ratio).maximum(-advantage * ratio.clamp(1 - clip, 1 + clip))
    return (correction * surrogate).sum() / normalizer
