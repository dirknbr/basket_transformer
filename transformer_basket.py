# -*- coding: utf-8 -*-
"""transformer basket
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(44)

food = ['bread', 'banana', 'butter', 'egg', 'milk', 'water', 'potato', 'meat', 
        'beer', 'soup', 'jam', 'orange', 'apple', 'cherry', 'plum']
trans_matrix = np.random.beta(2, 1, (len(food), len(food)))
# set diagonal to 0
np.fill_diagonal(trans_matrix, 0)
# normalize each row
trans_matrix = trans_matrix / trans_matrix.sum(axis=1, keepdims=True)

def sim(n=100, max_len=6):
   X = []
   for i in range(n):
    num_items = np.random.randint(2, max_len+1)
    items = []
    # get first item and after use trans matrix
    item = np.random.choice(food)
    items.append(item)
    for j in range(num_items-1):
        probs = trans_matrix[food.index(item)].copy()
        for prev_item in items:
            probs[food.index(prev_item)] = 0.0
        if probs.sum() > 0:
            probs /= probs.sum()
            item = np.random.choice(food, p=probs)
            items.append(item)
        else:
            break
    X.append(items)
   return X

X = sim(n=10000)
print(X[:10])


class PositionalEmbedding(layers.Layer):
    """Adds positional information to item embeddings."""
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_embeddings = layers.Embedding(
            input_dim=vocab_size, output_dim=embed_dim, mask_zero=True
        )
        self.position_embeddings = layers.Embedding(
            input_dim=sequence_length, output_dim=embed_dim
        )
        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def call(self, inputs):
        length = keras.ops.shape(inputs)[-1]
        positions = keras.ops.arange(start=0, stop=length, step=1)
        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)
        return embedded_tokens + embedded_positions

    def compute_mask(self, inputs, mask=None):
        return keras.ops.not_equal(inputs, 0)

class CausalTransformerBlock(layers.Layer):
    """Transformer block with causal masking for next-item prediction."""
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False, mask=None):
        # use_causal_mask=True ensures the model cannot "look ahead" at future items
        attn_output = self.att(inputs, inputs, use_causal_mask=True)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

def build_basket_model(vocab_size, max_seq_length, embed_dim=16, num_heads=2, ff_dim=16, dropout_rate=0.4):
    """Builds the complete next-item prediction model."""
    inputs = layers.Input(shape=(max_seq_length,), dtype=tf.int32)

    # 1. Embed items and their positions
    x = PositionalEmbedding(max_seq_length, vocab_size, embed_dim)(inputs)

    # 2. Process sequence through the Transformer
    x = CausalTransformerBlock(embed_dim, num_heads, ff_dim, rate=dropout_rate)(x)

    # 3. Extract the representation of the *last* item in the sequence
    #    (This represents the context needed to predict the next item)
    x = x[:, -1, :]

    # 4. Get raw scores (logits) for the next item
    logits = layers.Dense(vocab_size, kernel_regularizer=keras.regularizers.l2(0.01))(x)

    # 5. Mask out items that are already in the input basket
    # Convert input integers to multi-hot vectors (batch_size, vocab_size)
    presence_mask = keras.ops.one_hot(inputs, vocab_size)
    presence_mask = keras.ops.max(presence_mask, axis=1)
    masked_logits = logits - (presence_mask * 1e9)

    # 6. Apply softmax to the masked logits to get probabilities
    outputs = layers.Softmax()(masked_logits)

    return keras.Model(inputs=inputs, outputs=outputs, name="basket_transformer")


"""
Vocabulary Mapping: Convert your text sequences ["bread", "banana", "butter"] into integer sequences [14, 8, 42]. Reserve 0 for padding. Keras StringLookup is the cleanest way to do this.

Sequence Padding: Baskets have variable lengths. Use keras.preprocessing.sequence.pad_sequences to pad them to max_seq_length (usually pre-padding so the most recent items are at the end of the array).

Target Creation: Split your padded sequences into X (all items except the last) and y (the last item).

Compilation & Training: Compile the model using sparse_categorical_crossentropy (since y will be integer labels, not one-hot vectors) and call model.fit().
"""

# 1. Map food to int using StringLookup (0 is reserved for padding/OOV)
lookup = layers.StringLookup(vocabulary=food, mask_token=None)
X_encoded = [lookup(seq).numpy().tolist() for seq in X]

# 2. Target Creation: split into inputs (all items except the last) and targets (the last item)
inputs = [seq[:-1] for seq in X_encoded]
targets = [seq[-1] for seq in X_encoded]

# 3. Sequence Padding (pre-padding is default and ideal here)
input_max_seq_length = max([len(seq) for seq in inputs])
inputs_padded = keras.preprocessing.sequence.pad_sequences(
    inputs, maxlen=input_max_seq_length, padding='pre'
)
targets = np.array(targets)

train = np.arange(len(X) // 2)
test = np.arange(len(X) // 2, len(X))

X_train, y_train = inputs_padded[train], targets[train]
X_test, y_test = inputs_padded[test], targets[test]

vocab_size = len(lookup.get_vocabulary())

# Instantiate the model
model = build_basket_model(vocab_size=vocab_size, max_seq_length=input_max_seq_length)

# 4. Compilation & Training
optimizer = keras.optimizers.Adam(learning_rate=0.001, weight_decay=1e-4)
model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=32)

# --- Heuristic Rule Model Comparison ---
import collections

# The last item in the basket is at index -1 of the padded inputs
last_items_train = X_train[:, -1]
last_items_test = X_test[:, -1]

transitions = collections.defaultdict(collections.Counter)
for last_item, target in zip(last_items_train, y_train):
    transitions[last_item][target] += 1

best_next_item = {last_item: counts.most_common(1)[0][0] for last_item, counts in transitions.items()}
overall_most_common = collections.Counter(y_train).most_common(1)[0][0]

heuristic_preds = [best_next_item.get(item, overall_most_common) for item in last_items_test]
heuristic_accuracy = np.mean(np.array(heuristic_preds) == y_test)

print(f"\n--- Evaluation ---")
print(f"Heuristic Model Accuracy: {heuristic_accuracy:.4f}")

theoretical_maxes = np.max(trans_matrix, axis=1)
print(f"Theoretical Max Accuracy (from trans_matrix): {np.mean(theoretical_maxes):.4f}")

# --- Show Predictions ---
vocab = lookup.get_vocabulary()

def decode_sequence(seq):
    return [vocab[idx] for idx in seq if idx != 0]

print("\n--- 10 Training Examples ---")
train_preds = model.predict(X_train[:10], verbose=0)
for i in range(10):
    pred_idx = np.argmax(train_preds[i])
    input_seq = decode_sequence(X_train[i])
    true_item = vocab[y_train[i]]
    pred_item = vocab[pred_idx]
    print(f"Basket: {input_seq} -> True Next: {true_item} | Predicted: {pred_item}")

print("\n--- 10 Testing Examples ---")
test_preds = model.predict(X_test[:10], verbose=0)
for i in range(10):
    pred_idx = np.argmax(test_preds[i])
    input_seq = decode_sequence(X_test[i])
    true_item = vocab[y_test[i]]
    pred_item = vocab[pred_idx]
    print(f"Basket: {input_seq} -> True Next: {true_item} | Predicted: {pred_item}")
