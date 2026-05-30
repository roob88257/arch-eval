import os
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pypdf import PdfReader

print("=" * 85)
print(" ARCH-EVAL: Real Amazon PDF Report ──► Layer 3 Multi-Head Attention Fusion")
print("=" * 85)

# ==========================================
# 1. PARAMETERS & EMBEDDING SIMULATOR
# ==========================================
PDF_PATH = "data/amazon_report.pdf"
DIM = 12       # Total vector profile depth (must be divisible by num_heads)
NUM_HEADS = 3  # We will spin up 3 parallel attention lenses
HEAD_DIM = DIM // NUM_HEADS  # Each head gets a sub-profile size of 4 slots

def embed_text_to_tensor(text, embedding_dim=12):
    """Converts raw PDF text into a balanced structural tensor."""
    words = text.split()
    if len(words) == 0:
        return torch.zeros(1, 1, embedding_dim), []
        
    word_vectors = []
    cleaned_words = []
    
    for word in words[:10]:  # Limit to 10 words for clear 3-panel matrix plotting
        word_clean = word.strip(".,()\":;")
        if not word_clean: continue
        
        seed = sum(ord(c) for c in word_clean)
        torch.manual_seed(seed)
        word_vectors.append(torch.randn(embedding_dim))
        cleaned_words.append(word_clean)
        
    return torch.stack(word_vectors).unsqueeze(0), cleaned_words

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"Missing PDF at '{PDF_PATH}'. Place it in your data folder!")

# ==========================================
# 2. LOAD AMAZON PDF CONTENT
# ==========================================
print(f"Extracting textual context from '{PDF_PATH}'...")
reader = PdfReader(PDF_PATH)
raw_text = reader.pages[0].extract_text() or ""

x_input, dynamic_labels = embed_text_to_tensor(raw_text, DIM)
batch_size, seq_len, _ = x_input.shape

print(f"Extracted Text: {' '.join(dynamic_labels)}")
print(f"Base Feature Shape: {x_input.shape} (Batch: {batch_size}, Words: {seq_len}, Dim: {DIM})")

# ==========================================
# 3. EXECUTING MULTI-HEAD PROJECTIONS
# ==========================================
torch.manual_seed(42)
# Master Projection matrices
q_linear = nn.Linear(DIM, DIM, bias=False)
k_linear = nn.Linear(DIM, DIM, bias=False)
v_linear = nn.Linear(DIM, DIM, bias=False)

# Step A: Generate master role states
Q_master = q_linear(x_input)
K_master = k_linear(x_input)
V_master = v_linear(x_input)

# Step B: Split the master profiles into 3 distinct heads using tensor reshaping
# New Shape transformation: (1, 10, 12) ──► (1, 10, 3, 4) ──► (1, 3, 10, 4)
Q_heads = Q_master.view(batch_size, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
K_heads = K_master.view(batch_size, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
V_heads = V_master.view(batch_size, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)

print(f"Reshaped Heads Matrix Shape: {Q_heads.shape} (Batch, Heads, Words, Head_Dim)")

# Step C: Parallel Matrix Multiplication across all heads at the same time
raw_scores = torch.matmul(Q_heads, K_heads.transpose(-2, -1))
scaled_scores = raw_scores / math.sqrt(HEAD_DIM)
multi_head_attention = torch.softmax(scaled_scores, dim=-1)

# Step D: Fuse context with values and restore original shape
head_outputs = torch.matmul(multi_head_attention, V_heads)
# Transpose back and flatten: (1, 3, 10, 4) ──► (1, 10, 3, 4) ──► (1, 10, 12)
fused_context = head_outputs.transpose(1, 2).contiguous().view(batch_size, seq_len, DIM)

# Final output linear layer to let the heads pool their findings together
output_projection = nn.Linear(DIM, DIM)
final_mha_output = output_projection(fused_context)

print("✓ Layer 3: Multi-Head Attention grid calculated and fused successfully!")
print(f"Final Integrated Matrix Shape: {final_mha_output.shape}")

# ==========================================
# 4. PLOT MULTI-PANEL ATTENTION COMPARISON
# ==========================================
print("Generating multi-panel comparison visualization...")
fig, axes = plt.subplots(1, NUM_HEADS, figsize=(18, 5))

# Pull the raw values for our 3 custom heads
matrices = multi_head_attention[0].detach().numpy()

# Loop through each head to plot its independent perspective chart
for head_idx in range(NUM_HEADS):
    ax = axes[head_idx]
    matrix_to_plot = matrices[head_idx]
    
    im = ax.imshow(matrix_to_plot, cmap='plasma', interpolation='nearest')
    
    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(dynamic_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(seq_len))
    ax.set_yticklabels(dynamic_labels, fontsize=9)
    
    ax.set_title(f"Head Lens {head_idx + 1} Matrix Map", fontsize=11, fontweight='bold')
    fig.colorbar(im, ax=ax, shrink=0.7)

plt.suptitle("Layer 3 Framework: Multi-Head Parallel Attention Highways\n(Mined from Amazon PDF Page 1)", fontsize=13, y=1.05)
plt.tight_layout()

plt.savefig("multi_head_attention.png", dpi=300, bbox_inches='tight')
print("Success! Comparison chart exported as 'multi_head_attention.png'.")
print("=" * 85)