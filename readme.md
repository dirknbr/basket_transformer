# Basket Transformer

This project implements a Transformer-based neural network using TensorFlow and Keras to predict the next item a user will add to their shopping basket. 

It includes an end-to-end pipeline: synthetic data generation, tokenization, model construction, training, and evaluation against a statistical baseline.

## Features

* **Synthetic Data Generation:** Generates simulated shopping baskets using a 1st-order Markov chain approach. The underlying transition matrix is populated using a Beta distribution. The generator ensures that **no duplicate items** exist within a single basket by dynamically zeroing out probabilities for items already selected.
* **Custom Keras Layers:**
  * `PositionalEmbedding`: Combines traditional token embeddings with sequence positional embeddings.
  * `CausalTransformerBlock`: Uses Multi-Head Self-Attention with `use_causal_mask=True` to prevent the model from "looking ahead" at future sequence items.
* **Native Logit Masking:** Instead of relying on messy post-processing, the model architecture natively masks out the logits of items already present in the input sequence (by subtracting a massive number before the Softmax layer). This forces the model to learn to predict only novel items.
* **Strong Regularization:** Uses an L2 kernel regularizer, heavy dropout (`0.4`), and an Adam optimizer with weight decay to prevent the model from overfitting the highly noisy dataset.
* **Baseline Evaluation:** Evaluates the deep learning model against a simple heuristic rule (always predicting the most historically common next item for a given current item) and compares both to the theoretical maximum possible accuracy defined by the underlying probability matrix.

## Model Architecture

The core architecture is an auto-regressive sequence model with the following configuration:

1. **Inputs:** Variable-length sequences padded to the maximum sequence length (`max_seq_length`).
2. **Embedding Size:** 16 (`embed_dim`)
3. **Transformer Block:** 
   * Heads: 2
   * Feed-Forward Dimension: 16
   * Dropout Rate: 40%
4. **Output:** Extract the final token's representation, map it to the vocabulary size, mask out already-seen items, and output Softmax probabilities.

## Data Pipeline

1. **Vocabulary Mapping:** `keras.layers.StringLookup` translates food strings (e.g., `"bread"`) to integer tokens. `0` is reserved for sequence padding.
2. **Padding:** Sequences are pre-padded to ensure the Transformer extracts context relative to the correct alignment of the "latest" item.
3. **Targets:** For any given generated basket, the inputs are all items except the last, and the target is the final item.

## Usage

Ensure you have TensorFlow / Keras 3 installed, then run the script:

```bash
python transformer_basket.py
```

The script will:
1. Generate 10,000 synthetic basket sequences.
2. Train the Transformer model for 10 epochs.
3. Calculate the baseline heuristic accuracy and the theoretical upper-bound accuracy.
4. Print 10 sample predictions for both the training and testing sets.