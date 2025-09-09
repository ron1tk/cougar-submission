#!/usr/bin/env python3
"""
Example model implementation for GPU inference game.
Shows how to implement the BaseInferenceClient.
"""
BATCH_SIZE = 16
import sys
from pathlib import Path


# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


import numpy as np
import time
import argparse
from typing import Dict, List
import torch

from huggingface_hub import hf_hub_download

from client import BaseInferenceClient, PendingRequest, InferenceResponse
from model.inference_model import MultiTowerModel, ModelConfig

torch.set_default_dtype(torch.bfloat16)

def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


class NnInferenceClient(BaseInferenceClient):
    def __init__(
        self,
        num_symbols: int,
        server_host: str = "localhost",
        server_port: int = 8080,
        device: str | None = None,
        token: str | None = None,
    ):
        super().__init__(num_symbols, server_host, server_port)

        self.device = device or get_default_device()

        config = ModelConfig(
            hidden_size=2048,
            proj_size=4096,
            tower_depth=12,
            num_heads=8,
            num_features=79,
        )
        self.model = MultiTowerModel(config).to(self.device)

        nparams = sum(p.numel() for p in self.model.parameters())
        print(f"{nparams = }")

        with torch.autocast("cuda", dtype=torch.float16):
            self.states = {
                f"SYM_{num:03d}": self.model.init_state(BATCH_SIZE, self.device)
                for num in range(self.num_symbols)
            }

        weights_file = hf_hub_download(
            repo_id="jane-street-gpu-mode/hackathon",
            filename="state_dict.pt",
            token=token,
        )
        weights = torch.load(weights_file, weights_only=True)
        self.model.load_state_dict(weights)

        # Now compile
        try:
            self.model = torch.compile(self.model)
            print("✅ Using torch.compile with mode=max-autotune")
        except Exception as e:
            print(f"⚠️ torch.compile failed, falling back to eager mode: {e}")

    def process_batch(
        self, requests_by_symbol: Dict[str, List[PendingRequest]]
    ) -> InferenceResponse:
        unique_ids, preds = [], []
        start = time.time()

        # Flatten requests and keep track of symbols
        flattened_requests = []
        symbols_for_requests = []
        for symbol, requests in requests_by_symbol.items():
            flattened_requests.extend(requests)
            symbols_for_requests.extend([symbol] * len(requests))

        num_requests = len(flattened_requests)
        
        # Process in batches
        for i in range(0, num_requests, BATCH_SIZE):
            if i > 0: break  # Uncomment to process only the first batch

            batch_requests = flattened_requests[i:i + BATCH_SIZE]
            batch_symbols = symbols_for_requests[i:i + BATCH_SIZE]

            batch_size = len(batch_requests)

            # Pad with zeros if the batch is not full
            if batch_size < BATCH_SIZE:
                padding_size = BATCH_SIZE - batch_size
                
                # Create dummy requests (features will be zeros)
                dummy_requests = [PendingRequest(unique_id="-1", symbol="SYM_000", received_time=0.0, features=[0.0] * 79) for _ in range(padding_size)]
                dummy_symbols = ["SYM_000"] * padding_size  # Dummy symbol, won't affect state

                batch_requests.extend(dummy_requests)
                batch_symbols.extend(dummy_symbols)
                batch_size = BATCH_SIZE  # Update batch_size to BATCH_SIZE after padding

            # Batch the features
            features = torch.tensor([req.features for req in batch_requests], device=self.device)

            with torch.inference_mode():
                pred, new_states = self.model(features, self.states["SYM_000"]) # Pass in dummy state, since we update states individually

            # Extract predictions and unique IDs for valid requests (non-padded)
            for j in range(len(batch_requests)):
                if batch_requests[j].unique_id != "-1":  # Check if it's a real request
                    unique_ids.append(batch_requests[j].unique_id)
                    preds.append(pred[j].cpu().float().numpy().astype(float).tolist())

            # Update states based on the symbols
            for j in range(len(batch_requests)):
                symbol = batch_symbols[j]
                if batch_requests[j].unique_id != "-1":
                    self.states[symbol] = new_states  # Update state for the symbol

        end = time.time()
        elapsed = end - start
        if len(preds):
            # May not be a bad idea to print less often!
            print(f"{len(preds) = }, {elapsed = }, {elapsed / len(preds) = }")

        return InferenceResponse(
            unique_ids=unique_ids, predictions=preds, client_timestamp=time.time()
        )


def main():
    parser = argparse.ArgumentParser(description="Example inference client")
    parser.add_argument("--host", type=str, default="localhost", help="Server hostname")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument(
        "--num-symbols",
        type=int,
        default=20,
        help="Number of symbols in the tradeable universe",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face token to download the model (for testing before the hackathon)",
    )

    args = parser.parse_args()
    client = NnInferenceClient(
        num_symbols=args.num_symbols,
        server_host=args.host,
        server_port=args.port,
        token=args.token,
    )

    client.run()


if __name__ == "__main__":
    main()

