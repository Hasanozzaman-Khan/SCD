import torch
import traceback
from transformers import BartTokenizer, BartForConditionalGeneration
from typing import List


device = "cuda" if torch.cuda.is_available() else "cpu"


class BARTScorerUnidirectionalLogPPL:

    def __init__(
        self,
        device=device,
        max_length=1024,
        checkpoint="facebook/bart-base"
    ):
        self.device = device
        self.max_length = max_length

        self.tokenizer = BartTokenizer.from_pretrained(checkpoint)
        self.model = BartForConditionalGeneration.from_pretrained(checkpoint)

        self.model.to(self.device)
        self.model.eval()

    def load(self, path=None):
        """Load model weights."""
        if path is None:
            path = "models/bart.pth"

        self.model.load_state_dict(
            torch.load(path, map_location=self.device)
        )

        self.model.eval()

    def score(self, texts_x: List[dict], tokenized_y: dict, batch_size=4):

        scores = []

        for i in range(0, len(texts_x), batch_size):

            x_batch = texts_x[i:i + batch_size]

            try:
                with torch.no_grad():

                    # Source tokens (X)
                    x_ids = torch.stack([
                        x["input_ids"] for x in x_batch
                    ]).to(self.device)

                    x_mask = torch.stack([
                        x["attention_mask"] for x in x_batch
                    ]).to(self.device)

                    # Target tokens (Y)
                    y_ids = (
                        tokenized_y["input_ids"]
                        .unsqueeze(0)
                        .repeat(len(x_batch), 1)
                        .to(self.device)
                    )

                    y_mask = (
                        tokenized_y["attention_mask"]
                        .unsqueeze(0)
                        .repeat(len(x_batch), 1)
                        .to(self.device)
                    )

                    # Calculate P(Y | X)
                    outputs = self.model(
                        input_ids=x_ids,
                        attention_mask=x_mask,
                        labels=y_ids
                    )

                    # Token-level log probabilities
                    log_probs = torch.log_softmax(
                        outputs.logits, dim=-1
                    )

                    token_log_probs = log_probs.gather(
                        2,
                        y_ids.unsqueeze(-1)
                    ).squeeze(-1)

                    # Ignore padding tokens
                    token_log_probs = (
                        token_log_probs * y_mask.float()
                    )

                    # Average target-token log probability
                    token_lengths = y_mask.sum(dim=1).float()

                    batch_scores = (
                        token_log_probs.sum(dim=1) / token_lengths
                    )

                    scores.extend(batch_scores.cpu().tolist())

            except RuntimeError:
                traceback.print_exc()
                print("X batch:", x_batch)
                exit(1)

        return scores
