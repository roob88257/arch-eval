import os
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pypdf import PdfReader

print("=" * 70)
print(" ARCH-EVAL: Real Amazon PDF Report ──► GRU Gradient Decay Analysis")
print("=" * 70)

# ==========================================
# 1. CORE PARAMETERS & TEXT EMBEDDING FUNCTION
# ==========================================
# UPDATED PATH: Reaching inside your data subfolder
PDF_PATH = "data/amazon_report.pdf" 
INPUT_SIZE = 10   # Each word will be transformed into 10 numbers
HIDDEN_SIZE = 20  # The GRU's memory bank size

def embed_text_to_tensor(text, embedding_dim=10):
    """
    Simulates a text embedding layer. It cleans the words from the PDF 
    and maps them to a unique, consistent numeric vector.
    """
    words = text.split()
    if len(words) == 0:
        return torch.zeros(1, 1, embedding_dim)
        
    word_vectors = []
    for word in words:
        seed = sum(ord(c) for c in word)
        torch.manual_seed(seed)
        word_vectors.append(torch.randn(embedding_dim))
        
    return torch.stack(word_vectors).unsqueeze(0)

# Verify the file exists inside the data folder
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(
        f"Could not find your PDF at '{PDF_PATH}'. "
        f"Please make sure your file is named exactly 'amazon_report.pdf' "
        f"and is sitting inside your 'data' folder!"
    )

# ==========================================
# 2. EXTRACT TEXT PAGE-BY-PAGE
# ==========================================
print(f"Reading '{PDF_PATH}'...")
reader = PdfReader(PDF_PATH)
total_available_pages = len(reader.pages)
print(f"Successfully loaded PDF with {total_available_pages} total pages.")

# Define our page testing intervals
page_intervals = [1, 3, 5, 10, 15, 20]
page_intervals = [p for p in page_intervals if p <= total_available_pages]

# ==========================================
# 3. GRU ARCHITECTURE BLUEPRINT
# ==========================================
class AmazonGRU(nn.Module):
    def __init__(self):
        super(AmazonGRU, self).__init__()
        self.gru = nn.GRU(INPUT_SIZE, HIDDEN_SIZE, num_layers=2, batch_first=True)
        self.linear = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        out, h_n = self.gru(x)
        prediction = self.linear(out[:, -1, :])
        return prediction

# ==========================================
# 4. RUN THE LABORATORY EXPERIMENT
# ==========================================
gradient_norms = []
actual_word_counts = []

for num_pages in page_intervals:
    combined_text = ""
    for page_idx in range(num_pages):
        combined_text += reader.pages[page_idx].extract_text() or ""
    
    input_tensor = embed_text_to_tensor(combined_text, INPUT_SIZE)
    word_count = input_tensor.shape[1]
    actual_word_counts.append(word_count)
    
    torch.manual_seed(42)
    model = AmazonGRU()
    
    with torch.no_grad():
        for name, param in model.gru.named_parameters():
            if 'weight_hh' in name:
                nn.init.constant_(param, 0.35)
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
                
    criterion = nn.MSELoss()
    target = torch.tensor([[1.0]])
    
    output = model(input_tensor)
    loss = criterion(output, target)
    loss.backward()
    
    first_layer_grad = model.gru.weight_ih_l0.grad
    grad_norm = first_layer_grad.norm().item()
    gradient_norms.append(grad_norm)
    
    print(f"Scanned: {num_pages:2d} Pages ({word_count:5d} words) ──► First-Layer Gradient Power: {grad_norm:.6f}")

print("-" * 70)

# ==========================================
# 5. PLOT AND EXPORT THE REAL RESULTS
# ==========================================
print("Generating final portfolio graph...")
plt.figure(figsize=(10, 5))

plt.plot(page_intervals, gradient_norms, marker='o', color='darkred', linewidth=2.5, label="GRU Gradient Flow")

for i, txt in enumerate(actual_word_counts):
    plt.annotate(f"{txt} words", (page_intervals[i], gradient_norms[i]), 
                 textcoords="offset points", xytext=(0,10), ha='center', fontsize=8, color='blue')

plt.title("Vanishing Gradient Demonstration on Real Amazon Financial Report", fontsize=11, pad=15)
plt.xlabel("Amount of Text Processed (Number of PDF Pages)", fontsize=10)
plt.ylabel("Correction Signal Strength at Layer 0", fontsize=10)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

plt.savefig("vanishing_gradient.png", dpi=300, bbox_inches='tight')
print("Success! Realistic chart saved to your workspace as 'vanishing_gradient.png'.")
print("=" * 70)