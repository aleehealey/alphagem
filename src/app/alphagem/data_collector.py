"""
Data collection and management for RL training.
Handles gathering, storing, and creating datasets/dataloaders from game data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import deque
import numpy as np
from app.competition.interface import GameObservation, Bid, AuctionResult


@dataclass
class GameExperience:
    """Single experience from a game turn."""
    observation: GameObservation
    action: int  # bid amount
    reward: float  # will be set at end of game
    game_id: int
    turn_index: int


@dataclass
class GameTrajectory:
    """Complete trajectory for one game."""
    game_id: int
    experiences: List[GameExperience] = field(default_factory=list)
    final_score: Optional[int] = None
    final_reward: Optional[float] = None
    player_id: Optional[int] = None
    
    def add_experience(self, obs: GameObservation, action: int, turn_index: int):
        """Add an experience to this trajectory."""
        exp = GameExperience(
            observation=obs,
            action=action,
            reward=0.0,  # Will be set later
            game_id=self.game_id,
            turn_index=turn_index
        )
        self.experiences.append(exp)
    
    def set_reward(self, reward: float):
        """Set the reward for all experiences in this trajectory."""
        for exp in self.experiences:
            exp.reward = reward


class RLDataCollector:
    """
    Manages data collection, storage, and dataset creation for RL training.
    Each model should have its own instance.
    """
    
    def __init__(self, model_id: int, keep_last_n_rounds: int = 3):
        """
        Args:
            model_id: Unique identifier for this model
            keep_last_n_rounds: Number of recent rounds to keep for training
        """
        self.model_id = model_id
        self.keep_last_n_rounds = keep_last_n_rounds
        
        # Store trajectories by round (epoch)
        # Structure: {round_num: [GameTrajectory, ...]}
        self.round_trajectories: Dict[int, List[GameTrajectory]] = {}
        
        # Current game tracking
        self.current_game_id: int = 0
        self.current_trajectory: Optional[GameTrajectory] = None
        
        # Store active (unfinalized) trajectories for current round
        # This allows multiple games to be tracked simultaneously
        self.active_trajectories: List[GameTrajectory] = []
        
    def start_game(self, player_id: int) -> int:
        """Start a new game and return its ID."""
        self.current_game_id += 1
        self.current_trajectory = GameTrajectory(
            game_id=self.current_game_id,
            player_id=player_id
        )
        # Also add to active trajectories
        self.active_trajectories.append(self.current_trajectory)
        return self.current_game_id
    
    def record_action(self, obs: GameObservation, action: int, turn_index: int):
        """Record an action taken during the game."""
        if self.current_trajectory is None:
            raise ValueError("Must call start_game() before recording actions")
        self.current_trajectory.add_experience(obs, action, turn_index)
    
    def end_game(self, final_score: int, final_reward: float, round_num: int):
        """End the current game and store the trajectory."""
        # Try to use current_trajectory first
        trajectory = None
        if self.current_trajectory is not None:
            trajectory = self.current_trajectory
        elif self.active_trajectories:
            # Use the first unfinalized trajectory
            for traj in self.active_trajectories:
                if traj.final_score is None:
                    trajectory = traj
                    break
        
        if trajectory is None:
            raise ValueError("No active game to end")
        
        trajectory.final_score = final_score
        trajectory.final_reward = final_reward
        trajectory.set_reward(final_reward)
        
        # Store in round trajectories
        if round_num not in self.round_trajectories:
            self.round_trajectories[round_num] = []
        self.round_trajectories[round_num].append(trajectory)
        
        # Remove from active trajectories
        if trajectory in self.active_trajectories:
            self.active_trajectories.remove(trajectory)
        
        # Clear current_trajectory if it was the one we just finalized
        if self.current_trajectory == trajectory:
            self.current_trajectory = None
    
    def get_training_data(self, round_nums: List[int]) -> List[GameExperience]:
        """
        Get all experiences from specified rounds.
        
        Args:
            round_nums: List of round numbers to include
            
        Returns:
            List of all GameExperience objects from those rounds
        """
        all_experiences = []
        for round_num in round_nums:
            if round_num in self.round_trajectories:
                for trajectory in self.round_trajectories[round_num]:
                    all_experiences.extend(trajectory.experiences)
        return all_experiences
    
    def get_last_n_rounds(self, current_round: int) -> List[int]:
        """Get the last N round numbers up to current_round."""
        available_rounds = sorted([r for r in self.round_trajectories.keys() if r <= current_round])
        if len(available_rounds) <= self.keep_last_n_rounds:
            return available_rounds
        return available_rounds[-self.keep_last_n_rounds:]
    
    def cleanup_old_rounds(self, current_round: int):
        """Remove rounds older than keep_last_n_rounds."""
        rounds_to_keep = self.get_last_n_rounds(current_round)
        rounds_to_remove = [r for r in self.round_trajectories.keys() if r not in rounds_to_keep]
        for round_num in rounds_to_remove:
            del self.round_trajectories[round_num]
    
    def get_dataset_size(self, round_nums: List[int]) -> int:
        """Get the total number of experiences in specified rounds."""
        return len(self.get_training_data(round_nums))


class RLDataset(Dataset):
    """PyTorch Dataset for RL training data."""
    
    def __init__(self, experiences: List[GameExperience], model):
        """
        Args:
            experiences: List of GameExperience objects
            model: AlphaGem model instance (for encoding observations)
        """
        self.experiences = experiences
        self.model = model
    
    def __len__(self):
        return len(self.experiences)
    
    def __getitem__(self, idx):
        exp = self.experiences[idx]
        
        # Encode observation
        encoded_obs = self.model.encode_input(exp.observation)
        obs_tensor = torch.FloatTensor(encoded_obs)
        
        # Action (bid amount) - we'll use this for supervised learning on value head
        action = torch.tensor(exp.action, dtype=torch.long)
        
        # Reward
        reward = torch.tensor(exp.reward, dtype=torch.float32)
        
        return {
            'observation': obs_tensor,
            'action': action,
            'reward': reward,
            'game_id': exp.game_id,
            'turn_index': exp.turn_index
        }


def create_dataloader(
    experiences: List[GameExperience],
    model,
    batch_size: int = 32,
    shuffle: bool = True
) -> DataLoader:
    """
    Create a DataLoader from experiences.
    
    Args:
        experiences: List of GameExperience objects
        model: AlphaGem model instance
        batch_size: Batch size for training
        shuffle: Whether to shuffle the data
        
    Returns:
        DataLoader ready for training
    """
    dataset = RLDataset(experiences, model)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=torch.cuda.is_available()
    )
