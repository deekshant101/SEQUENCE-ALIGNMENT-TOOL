import numpy as np
import matplotlib.pyplot as plt
from Bio import SeqIO  # For FASTA file reading
from rich import print  # For colored terminal output
from rich.text import Text

# **Read FASTA File**
def read_fasta(file_name):
    sequences = []
    for record in SeqIO.parse(file_name, "fasta"):
        sequences.append(str(record.seq))
    return sequences

# **Alignment Score and Percentage Identity Calculation**
def calculate_alignment_score(aligned_seq1, aligned_seq2, match=1, mismatch=-1, gap=-2):
    score = 0
    matches = 0
    total = len(aligned_seq1)

    for i in range(total):
        if aligned_seq1[i] == aligned_seq2[i]:
            score += match
            matches += 1
        elif aligned_seq1[i] == "-" or aligned_seq2[i] == "-":
            score += gap
        else:
            score += mismatch

    identity = (matches / total) * 100  # Percentage identity
    return score, identity

# **Needleman-Wunsch (Global Alignment) Algorithm**
def needleman_wunsch(seq1, seq2, match=1, mismatch=-1, gap=-2):
    len1, len2 = len(seq1), len(seq2)
    matrix = np.zeros((len1 + 1, len2 + 1))

    for i in range(len1 + 1):
        matrix[i][0] = i * gap
    for j in range(len2 + 1):
        matrix[0][j] = j * gap

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            match_score = match if seq1[i - 1] == seq2[j - 1] else mismatch
            matrix[i][j] = max(
                matrix[i - 1][j - 1] + match_score,
                matrix[i - 1][j] + gap,
                matrix[i][j - 1] + gap
            )

    aligned_seq1, aligned_seq2 = "", ""
    i, j = len1, len2
    while i > 0 and j > 0:
        score = matrix[i][j]
        diagonal = matrix[i - 1][j - 1]
        up = matrix[i - 1][j]
        left = matrix[i][j - 1]

        if score == diagonal + (match if seq1[i - 1] == seq2[j - 1] else mismatch):
            aligned_seq1 = seq1[i - 1] + aligned_seq1
            aligned_seq2 = seq2[j - 1] + aligned_seq2
            i -= 1
            j -= 1
        elif score == up + gap:
            aligned_seq1 = seq1[i - 1] + aligned_seq1
            aligned_seq2 = "-" + aligned_seq2
            i -= 1
        elif score == left + gap:
            aligned_seq1 = "-" + aligned_seq1
            aligned_seq2 = seq2[j - 1] + aligned_seq2
            j -= 1

    return aligned_seq1, aligned_seq2, matrix

# **Smith-Waterman (Local Alignment) Algorithm**
def smith_waterman(seq1, seq2, match=2, mismatch=-1, gap=-2):
    len1, len2 = len(seq1), len(seq2)
    matrix = np.zeros((len1 + 1, len2 + 1))
    traceback = np.zeros((len1 + 1, len2 + 1), dtype=int)

    max_score = 0
    max_pos = (0, 0)

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            match_score = match if seq1[i - 1] == seq2[j - 1] else mismatch
            scores = [
                0,
                matrix[i - 1][j - 1] + match_score,
                matrix[i - 1][j] + gap,
                matrix[i][j - 1] + gap
            ]
            matrix[i][j] = max(scores)
            traceback[i][j] = scores.index(matrix[i][j])

            if matrix[i][j] > max_score:
                max_score = matrix[i][j]
                max_pos = (i, j)

    aligned_seq1, aligned_seq2 = "", ""
    i, j = max_pos
    while matrix[i][j] > 0:
        if traceback[i][j] == 1:
            aligned_seq1 = seq1[i - 1] + aligned_seq1
            aligned_seq2 = seq2[j - 1] + aligned_seq2
            i -= 1
            j -= 1
        elif traceback[i][j] == 2:
            aligned_seq1 = seq1[i - 1] + aligned_seq1
            aligned_seq2 = "-" + aligned_seq2
            i -= 1
        elif traceback[i][j] == 3:
            aligned_seq1 = "-" + aligned_seq1
            aligned_seq2 = seq2[j - 1] + aligned_seq2
            j -= 1

    return aligned_seq1, aligned_seq2, matrix

# **Plot Scoring Matrix**
def plot_matrix(matrix, title="Scoring Matrix"):
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, cmap="coolwarm", interpolation="nearest")
    plt.colorbar(label="Score")
    plt.title(title)
    plt.xlabel("Sequence 2")
    plt.ylabel("Sequence 1")
    plt.show()

# **Print Scoring Matrix in Terminal**
def print_scoring_matrix(matrix):
    print("\n[bold cyan]Scoring Matrix:[/bold cyan]")
    for row in matrix:
        print(" ".join(f"{int(cell):3}" for cell in row))  # Formatting for readability

# **Color-Coded Alignment Display**
def display_alignment(seq1, seq2):
    text1 = Text()
    text2 = Text()

    for a, b in zip(seq1, seq2):
        if a == b:  
            text1.append(a, style="bold green")  # Match
            text2.append(b, style="bold green")
        elif a == "-" or b == "-":
            text1.append(a, style="bold red")  # Gap
            text2.append(b, style="bold red")
        else:
            text1.append(a, style="bold yellow")  # Mismatch
            text2.append(b, style="bold yellow")

    print("\n[bold cyan]Aligned Sequences:[/bold cyan]")
    print(text1)
    print(text2)

# **User Input Handling**
choice = input("Enter 'manual' for input or 'fasta' to load from file: ").strip().lower()

if choice == "fasta":
    fasta_file1 = input("Enter the first FASTA file name: ").strip()
    fasta_file2 = input("Enter the second FASTA file name: ").strip()
    
    sequences1 = read_fasta(fasta_file1)
    sequences2 = read_fasta(fasta_file2)

    if len(sequences1) == 0 or len(sequences2) == 0:
        print("[bold red]Error: One or both FASTA files are empty.[/bold red]")
        exit()
    
    seq1, seq2 = sequences1[0], sequences2[0]
else:
    seq1 = input("Enter first DNA sequence: ").upper().strip()
    seq2 = input("Enter second DNA sequence: ").upper().strip()

if not seq1 or not seq2:
    print("[bold red]Error: Please enter valid DNA sequences.[/bold red]")
else:
    algo_choice = input("Choose alignment algorithm: 'global' or 'local': ").strip().lower()

    if algo_choice == "global":
        aligned_seq1, aligned_seq2, matrix = needleman_wunsch(seq1, seq2)
    else:
        aligned_seq1, aligned_seq2, matrix = smith_waterman(seq1, seq2)
    
    print_scoring_matrix(matrix)  # Print matrix in terminal
    plot_matrix(matrix, f"{algo_choice.capitalize()} Scoring Matrix")  # Plot scoring matrix
    
    score, identity = calculate_alignment_score(aligned_seq1, aligned_seq2)
     
    display_alignment(aligned_seq1, aligned_seq2)
    print(f"\n[bold cyan]Alignment Score:[/bold cyan] {score}")
    print(f"[bold cyan]Percentage Identity:[/bold cyan] {identity:.2f}%")


