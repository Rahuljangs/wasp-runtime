"""Neuron Partitioner: clusters routed neurons into expert groups.

Step 2 of WASP-CMoE conversion. Takes the routed neurons and groups them
by co-activation patterns so that neurons that fire together are in the
same expert. Router is built analytically from activation centroids.
"""

import torch
import numpy as np
from dataclasses import dataclass

from wasp_runtime.neuron_analyzer import NeuronProfile


@dataclass 
class ExpertPartition:
    """Result of neuron partitioning for one FFN layer."""
    layer_idx: int
    n_experts: int
    n_shared: int
    shared_indices: np.ndarray        # [n_shared] -- neuron indices always active
    expert_assignments: np.ndarray    # [n_routed] -- which expert each routed neuron belongs to
    routed_indices: np.ndarray        # [n_routed] -- original neuron indices
    expert_centroids: np.ndarray      # [n_experts, d_model] -- activation centroids per expert
    neurons_per_expert: list[np.ndarray]  # list of neuron index arrays per expert


def partition_neurons(
    profile: NeuronProfile,
    n_experts: int = 8,
) -> ExpertPartition:
    """Partition routed neurons into expert groups via balanced K-means.
    
    Args:
        profile: NeuronProfile from analyzer
        n_experts: number of routed expert groups
    Returns:
        ExpertPartition with neuron assignments
    """
    shared_indices = np.where(profile.shared_mask)[0]
    routed_indices = np.where(profile.routed_mask)[0]
    
    if len(routed_indices) == 0:
        return ExpertPartition(
            layer_idx=profile.layer_idx,
            n_experts=0, n_shared=len(shared_indices),
            shared_indices=shared_indices,
            expert_assignments=np.array([], dtype=int),
            routed_indices=routed_indices,
            expert_centroids=np.array([]),
            neurons_per_expert=[],
        )
    
    # Get co-activation patterns for routed neurons only
    routed_activations = profile.activation_matrix[:, routed_indices]  # [n_samples, n_routed]
    
    # Cluster by co-activation pattern (which neurons fire together)
    # Use activation pattern as feature vector for each neuron
    # Transpose: each neuron is a data point, each sample is a feature
    neuron_features = routed_activations.T.astype(np.float32)  # [n_routed, n_samples]
    
    # Balanced K-means: ensure roughly equal neurons per expert
    assignments = _balanced_kmeans(neuron_features, n_experts, n_iters=30)
    
    # Compute expert centroids in activation space
    centroids = np.zeros((n_experts, neuron_features.shape[1]), dtype=np.float32)
    neurons_per_expert = []
    
    for k in range(n_experts):
        mask = (assignments == k)
        if mask.sum() > 0:
            centroids[k] = neuron_features[mask].mean(axis=0)
            neurons_per_expert.append(routed_indices[mask])
        else:
            neurons_per_expert.append(np.array([], dtype=int))
    
    return ExpertPartition(
        layer_idx=profile.layer_idx,
        n_experts=n_experts,
        n_shared=len(shared_indices),
        shared_indices=shared_indices,
        expert_assignments=assignments,
        routed_indices=routed_indices,
        expert_centroids=centroids,
        neurons_per_expert=neurons_per_expert,
    )


def _balanced_kmeans(data: np.ndarray, n_clusters: int, n_iters: int = 30) -> np.ndarray:
    """Balanced K-means: each cluster gets roughly equal points."""
    n = data.shape[0]
    target_size = n // n_clusters
    
    # Initialize centroids
    perm = np.random.permutation(n)[:n_clusters]
    centroids = data[perm].copy()
    
    assignments = np.zeros(n, dtype=int)
    
    for iteration in range(n_iters):
        # Compute distances
        # Use dot product similarity (faster than L2 for binary features)
        similarities = data @ centroids.T  # [n, k]
        
        # Balanced assignment: greedy, assign closest unassigned point to each cluster
        assigned = np.zeros(n, dtype=bool)
        cluster_counts = np.zeros(n_clusters, dtype=int)
        new_assignments = np.full(n, -1, dtype=int)
        
        # Sort all (point, cluster) pairs by similarity (descending)
        flat_sims = similarities.flatten()
        sorted_idx = np.argsort(-flat_sims)
        
        for flat_i in sorted_idx:
            point = flat_i // n_clusters
            cluster = flat_i % n_clusters
            
            if assigned[point]:
                continue
            if cluster_counts[cluster] >= target_size + 1:
                continue
            
            new_assignments[point] = cluster
            assigned[point] = True
            cluster_counts[cluster] += 1
            
            if assigned.all():
                break
        
        # Assign any remaining unassigned points to nearest non-full cluster
        for i in range(n):
            if new_assignments[i] == -1:
                for k in np.argsort(-similarities[i]):
                    if cluster_counts[k] < target_size + 2:
                        new_assignments[i] = k
                        cluster_counts[k] += 1
                        break
                if new_assignments[i] == -1:
                    new_assignments[i] = 0
        
        assignments = new_assignments
        
        # Update centroids
        for k in range(n_clusters):
            mask = (assignments == k)
            if mask.sum() > 0:
                centroids[k] = data[mask].mean(axis=0)
    
    return assignments
