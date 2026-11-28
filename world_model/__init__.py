"""Vision-based world models for evaluating decision-relevant prediction error.

Package layout and the dependency rules between subpackages are documented in
README.md. The most important rule is that `models`, `planning`, `data`, and
`training` never import `envs.privileged` or `evaluation`: the agent pipeline
only ever sees observations.
"""
