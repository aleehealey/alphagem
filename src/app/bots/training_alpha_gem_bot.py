"""
AlphaGemBot wrapper that collects data during gameplay for RL training.
"""

from __future__ import annotations
from typing import Optional
from app.competition.interface import *
from app.alphagem.alpha_gem import AlphaGem
from app.bots.alpha_gem_bot import AlphaGemBot
from app.alphagem.data_collector import RLDataCollector
import torch


class TrainingAlphaGemBot(AlphaGemBot):
    """
    AlphaGemBot that collects training data during gameplay.
    """
    
    def __init__(
        self,
        model: AlphaGem,
        data_collector: RLDataCollector,
        round_num: int,
        name: str = "TrainingAlphaGem",
        training_mode: bool = False
    ):
        """
        Args:
            model: AlphaGem model instance
            data_collector: RLDataCollector instance for this model
            round_num: Current training round/epoch number
            name: Bot name
            training_mode: If True, model is in training mode (for exploration)
        """
        super().__init__(model, name)
        self.data_collector = data_collector
        self.round_num = round_num
        self.training_mode = training_mode
        
        # Game state tracking
        self.current_game_id: Optional[int] = None
        self.player_id: Optional[int] = None
        self.turn_index: int = 0
        
        # Set model to training mode if needed
        if training_mode:
            self.model.train()
        else:
            self.model.eval()
    
    def on_game_start(self, obs: GameObservation) -> None:
        """Called at game start - initialize data collection."""
        super().on_game_start(obs)
        
        # Get player ID from observation
        self.player_id = obs.private.player_id
        
        # Start new game in data collector
        self.current_game_id = self.data_collector.start_game(self.player_id)
        self.turn_index = 0
    
    def get_bid(self, obs: GameObservation) -> Bid:
        """Get bid and record the action for training."""
        # Get bid from parent class
        bid = super().get_bid(obs)
        
        # Record the action if we're collecting data
        if self.current_game_id is not None:
            self.data_collector.record_action(
                obs=obs,
                action=bid.bid_amount,
                turn_index=self.turn_index
            )
        
        self.turn_index += 1
        return bid
    
    def on_game_end(self, obs: GameObservation) -> None:
        """Called at game end - finalize data collection with reward."""
        super().on_game_end(obs)
        
        # Get final scores from observation
        if self.current_game_id is not None and self.player_id is not None:
            # Extract scores from public state
            public_state = obs.public
            my_score = None
            opponent_scores = []
            
            for player in public_state.players:
                # Calculate score (cash + gem values + investments + trinkets - loans)
                # This is a simplified version - actual score calculation is in game engine
                # We'll get the actual final score from the game result
                if player.player_id == self.player_id:
                    # We'll set this from the game result
                    pass
                else:
                    opponent_scores.append(0)  # Placeholder
            
            # Note: We need to get the actual final score from the game result
            # This will be set by the training loop after the game ends
            # For now, we'll just mark the game as ended
            # The training loop will call data_collector.end_game() with the actual reward
        
        # Reset game state
        self.current_game_id = None
        self.player_id = None
        self.turn_index = 0
