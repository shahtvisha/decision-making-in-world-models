"""Trajectory storage, dataset construction, and collection.

Stored trajectories contain only agent-visible information (observations,
actions, termination flags) plus identifiers (episode id, environment seed).
They contain no rewards or simulator state.
"""
