"""Model-predictive control over learned latent dynamics.

Planning sees only encoded observations and the encoded goal image. It must
never import `world_model.envs.privileged` or `world_model.evaluation`.
"""
