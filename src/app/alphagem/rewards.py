"""
Reward computation functions for RL training.
Easy to modify and experiment with different reward schemes.
"""

import numpy as np
from typing import List, Tuple, Dict


def compute_reward_from_final_score(
    my_score: int,
    opponent_scores: List[int],
    normalize: bool = True,
    use_tanh: bool = True,
    scale_factor: float = 0.01
) -> float:
    """
    Compute reward based on final score.
    
    Reward is proportional to:
    - How much the bot won or lost by (score margin)
    - Normalized and bounded using tanh
    
    Args:
        my_score: The bot's final score
        opponent_scores: List of opponent scores
        normalize: Whether to normalize the reward
        use_tanh: Whether to use tanh to bound the reward
        scale_factor: Scaling factor for the margin before tanh
        
    Returns:
        Reward value (positive for wins, negative for losses)
    """
    if not opponent_scores:
        return 0.0
    
    # Compute average opponent score
    avg_opponent_score = np.mean(opponent_scores)
    
    # Compute margin (how much we won/lost by)
    margin = my_score - avg_opponent_score
    
    # Normalize by average score if requested
    if normalize and avg_opponent_score > 0:
        normalized_margin = margin / avg_opponent_score
    else:
        normalized_margin = margin
    
    # Apply scaling
    scaled_margin = normalized_margin * scale_factor
    
    # Apply tanh to bound the reward
    if use_tanh:
        reward = np.tanh(scaled_margin)
    else:
        # Clamp to [-1, 1] if not using tanh
        reward = np.clip(scaled_margin, -1.0, 1.0)
    
    return float(reward)


def compute_reward_from_money_margin(
    my_score: int,
    opponent_scores: List[int],
    starting_cash: int = 30,
    normalize: bool = True,
    use_tanh: bool = True,
    scale_factor: float = 0.1
) -> float:
    """
    Compute reward based on money margin (how much money was gained/lost).
    
    This treats the score as money gained/lost from starting cash.
    
    Args:
        my_score: The bot's final score
        opponent_scores: List of opponent scores
        starting_cash: Starting cash amount (default 30 for 3 players)
        normalize: Whether to normalize the reward
        use_tanh: Whether to use tanh to bound the reward
        scale_factor: Scaling factor for the margin before tanh
        
    Returns:
        Reward value (positive for gains, negative for losses)
    """
    if not opponent_scores:
        return 0.0
    
    # Compute money gained/lost from starting cash
    my_gain = my_score - starting_cash
    opponent_gains = [score - starting_cash for score in opponent_scores]
    avg_opponent_gain = np.mean(opponent_gains)
    
    # Compute margin
    margin = my_gain - avg_opponent_gain
    
    # Normalize by starting cash if requested
    if normalize and starting_cash > 0:
        normalized_margin = margin / starting_cash
    else:
        normalized_margin = margin
    
    # Apply scaling
    scaled_margin = normalized_margin * scale_factor
    
    # Apply tanh to bound the reward
    if use_tanh:
        reward = np.tanh(scaled_margin)
    else:
        reward = np.clip(scaled_margin, -1.0, 1.0)
    
    return float(reward)


def compute_reward_from_rank(
    my_score: int,
    all_scores: List[int],
    my_player_id: int,
    num_players: int,
    use_tanh: bool = True
) -> float:
    """
    Compute reward based on final rank (1st, 2nd, 3rd, etc.).
    
    Args:
        my_score: The bot's final score
        all_scores: List of all player scores (including mine)
        my_player_id: The bot's player ID
        num_players: Total number of players
        use_tanh: Whether to use tanh (not really needed for rank-based)
        
    Returns:
        Reward value (higher for better ranks)
    """
    # Sort scores to determine rank
    sorted_scores = sorted(enumerate(all_scores), key=lambda x: x[1], reverse=True)
    
    # Find my rank (1-indexed, 1 is best)
    my_rank = next(rank for rank, (pid, score) in enumerate(sorted_scores, 1) if pid == my_player_id)
    
    # Convert rank to reward: 1st = 1.0, last = -1.0
    # Linear interpolation
    reward = 1.0 - 2.0 * (my_rank - 1) / (num_players - 1)
    
    if use_tanh:
        reward = np.tanh(reward)
    
    return float(reward)


# Default reward function - easy to change
def compute_game_reward(
    my_score: int,
    opponent_scores: List[int],
    reward_type: str = "score_margin"
) -> float:
    """
    Main reward computation function. Easy to modify to experiment with different schemes.
    
    Args:
        my_score: The bot's final score
        opponent_scores: List of opponent scores
        reward_type: Type of reward computation
            - "score_margin": Based on score margin (default)
            - "money_margin": Based on money gained/lost
            - "rank": Based on final rank
            
    Returns:
        Reward value
    """
    if reward_type == "score_margin":
        return compute_reward_from_final_score(my_score, opponent_scores)
    elif reward_type == "money_margin":
        return compute_reward_from_money_margin(my_score, opponent_scores)
    elif reward_type == "rank":
        # Need all scores for rank-based
        all_scores = [my_score] + opponent_scores
        return compute_reward_from_rank(my_score, all_scores, 0, len(all_scores))
    else:
        raise ValueError(f"Unknown reward_type: {reward_type}")
