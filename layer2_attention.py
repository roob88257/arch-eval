import os
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pypdf import PdfReader

print("=" * 75)
print(" ARCH-EVAL: Real Amazon PDF Report ──► Transformer Self-Attention Grid")
print("=" * 75)

# ==========================================
# 1. PARAMETERS & TEXT EMBEDDING FUNCTION
# ==========================================
PDF_PATH = "data/amazon_report.pdf"
DIM = 8  # Word Vector Dimension (Each word is mapped to 8 numbers)

def embed_text_to_tensor(text, embedding_dim=8):
    """Converts text words into stable numerical vectors."""
    words = text.split()
    if len(words) == 0:
        return torch.zeros(1, 1, embedding_dim), []
        
    word_vectors = []
    cleaned_words = []
    
    # We will limit our visual map to the first 12 words of a section 
    # so the resulting 12x12 grid is easily readable on a chart
    for word in words[:12]:
        # Clean punctuation for a sharper visual map
        word_clean = word.strip(".,()\":;")
        if not word_clean: continue
        
        seed = sum(ord(c) for c in word_clean)
        torch.manual_seed(seed)
        word_vectors.append(torch.randn(embedding_dim))
        cleaned_words.append(word_clean)
        
    return torch.stack(word_vectors).unsqueeze(0), cleaned_words

# Verify PDF exists
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"Could not find PDF at '{PDF_PATH}'. Place it in your data folder!")

# ==========================================
# 2. EXTRACT SECTOR OF TEXT FROM AMAZON PDF
# ==========================================
print(f"Reading real financial context from '{PDF_PATH}'...")
reader = PdfReader(PDF_PATH)

# Extract text from page 1 to capture the introductory financial summary
raw_text = reader.pages[0].extract_text() or ""

# Convert real words into our model vectors
x_input, dynamic_labels = embed_text_to_tensor(raw_text, DIM)
seq_len = x_input.shape[1]

print(f"Extracted Sentence Segment: {' '.join(dynamic_labels)}")
print(f"Sequence Shape: {x_input.shape} (1 Batch, {seq_len} Words, {DIM}-dimensional vectors)")

# ==========================================
# 3. BUILD THE SCALED DOT-PRODUCT ATTENTION
# ==========================================
# Instantiating the Q, K, V Projection Matrices
torch.manual_seed(123) # Keep internal projection weights stable
query_projection = nn.Linear(DIM, DIM, bias=False)
key_projection   = nn.Linear(DIM, DIM, bias=False)
value_projection = nn.Linear(DIM, DIM, bias=False)

# Step A: Transform input vectors into specialized attention tensors
Q = query_projection(x_input)  # "What context am I hunting for?"
K = key_projection(x_input)    # "What information criteria do I hold?"
V = value_projection(x_input)  # "What is my raw textual value?"

# Step B: Multiply Q by K-Transpose to map every word's connection to every other word
# This creates the direct cross-document communication bridges!
scores = torch.matmul(Q, K.transpose(-2, -1))

# Step C: Scale scores down by the square root of dimensions to maintain mathematical stability
scaled_scores = scores / math.sqrt(DIM)

# Step D: Apply Softmax to translate raw scores into clear link percentages (0.0 to 1.0)
attention_matrix = torch.softmax(scaled_scores, dim=-1)

# Step E: Multiply the matrix percentages by the Values to generate the final context output
output = torch.matmul(attention_matrix, V)

print("✓ Transformer Attention Matrix calculated successfully!")

# ==========================================
# 4. PLOT THE DIRECT ATTENTION HIGHWAY
# ==========================================
print("Plotting your real text attention connection map...")

# Rip the raw matrix numbers out of the PyTorch tracking system
matrix_to_plot = attention_matrix[0].detach().numpy()

plt.figure(figsize=(8, 7))
# Display the grid matrix using a color heat-map
plt.imshow(matrix_to_plot, cmap='viridis', interpolation='nearest')
plt.colorbar(label='Attention Weight (Bypasses Sequential Steps Entirely)')

# Label both axes with the actual words mined from your Amazon report
plt.xticks(range(seq_len), dynamic_labels, rotation=45, ha='right', fontsize=9)
plt.yticks(range(seq_len), dynamic_labels, fontsize=9)

plt.title("Transformer Layer 2: Direct Word-to-Word Attention Highway\n(Mined from Amazon PDF Page 1)", fontsize=11, pad=15)
plt.tight_layout()

plt.savefig("attention_matrix.png", dpi=300)
print("Success! File saved to your project directory as 'attention_matrix.png'.")
print("=" * 75)