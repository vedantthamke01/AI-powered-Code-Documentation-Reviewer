
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


class ModernBERTEmbedding:

    def __init__(self):

        # Correct public Hugging Face model
        self.model_name = "nomic-ai/modernbert-embed-base"

        # Select CPU or GPU
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Loading ModernBERT model...")
        print("Device:", self.device)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        # Load pretrained model
        self.model = AutoModel.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)
        self.model.eval()

        print("ModernBERT loaded successfully!")

    # Combine token vectors into one sentence vector
    def mean_pooling(self, model_output, attention_mask):

        token_embeddings = model_output.last_hidden_state

        mask = attention_mask.unsqueeze(-1).float()

        summed_embeddings = torch.sum(
            token_embeddings * mask,
            dim=1
        )

        token_counts = torch.clamp(
            mask.sum(dim=1),
            min=1e-9
        )

        return summed_embeddings / token_counts

    # Generate embeddings
    def generate_embeddings(self, texts, input_type="document"):

        if not texts:
            return []

        # Add the correct prefix
        if input_type == "document":

            texts = [
                "search_document: " + text
                for text in texts
            ]

        elif input_type == "query":

            texts = [
                "search_query: " + text
                for text in texts
            ]

        else:
            raise ValueError(
                "input_type must be document or query"
            )

        # Convert text into tokens
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        # Move inputs to CPU or GPU
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Run the model
        with torch.no_grad():

            outputs = self.model(**inputs)

            # Generate sentence vectors
            embeddings = self.mean_pooling(
                outputs,
                inputs["attention_mask"]
            )

            # Normalize vectors
            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1
            )

        # Return NumPy vectors
        return embeddings.cpu().numpy()
