# GraphRAG Link Prediction Report

## Project Overview

Large Language Models (LLMs) are strong at language tasks, but they can produce incorrect answers when they lack the right context. A common solution is Retrieval-Augmented Generation (RAG), where relevant information is retrieved before generation.

Traditional RAG systems often rely on keyword similarity. This can miss hidden relationships that do not share obvious terms. GraphRAG addresses this by representing knowledge as a graph and traversing relationship paths.

This project builds a simplified GraphRAG-style retrieval module by framing retrieval as a **link prediction** problem on a directed social trust graph. If a method predicts a strong missing link from node A to node B, then B is treated as relevant context for A.

## Dataset

We use the SNAP Wikipedia Vote Network:

- **Nodes:** Wikipedia users/editors
- **Directed edge `u -> v`:** user `u` voted for user `v`

Dataset source: [SNAP wiki-Vote](https://snap.stanford.edu/data/wiki-Vote.html)

## Problem Framing

The objective is to predict missing directed edges. In GraphRAG terms, this approximates "retrieving relevant context nodes" through graph structure.

- A predicted edge with a high score implies strong relevance.
- Better link prediction implies better graph-based retrieval quality.

## Data Processing and Split Strategy

The raw text file is parsed into a directed graph, skipping comment lines and self-loops.

To create an evaluation environment:

- **Training set:** 80% of observed edges
- **Testing set (positives):** 20% of observed edges, hidden during scoring

This is done with a random edge split (seed-controlled for reproducibility).

### Negative Sampling

For each source node that appears in test positives, we sample non-existing outgoing edges as negatives. Candidate targets for ranking are:

1. true hidden positive targets
2. sampled negative targets

This avoids expensive all-pairs scoring and aligns with practical Top-K recommendation evaluation.

## Algorithms Implemented

We implemented four graph-based scoring methods:

1. **Common Neighbors (CN)**
  Counts shared structural neighbors between source and target.
2. **Jaccard Coefficient**
  Shared neighbors normalized by the union of neighborhoods.
3. **Adamic/Adar (AA)**
  Similar to neighbor overlap, but gives higher weight to rare shared neighbors.
4. **Personalized PageRank (PPR)**
  Source-conditioned random walk with restart to capture indirect paths.

## Evaluation Protocol

Each algorithm scores candidate links for each source node, then ranks candidates by descending score. We evaluate Top-K retrieval quality for `K = 5..20`.

### Metric: Precision@K

For source node `u`:

`Precision@K(u) = |TopK(u) ∩ TruePositives(u)| / K`

We report:

- **Macro Precision@K:** average over source nodes
- **Micro Precision@K:** total hits divided by total predictions

## Experimental Setup

- Train/test split: 80/20 random edge split
- K values: 5 to 20
- Seeds: 42, 43, 44
- Algorithms: CN, Jaccard, Adamic/Adar, Personalized PageRank
- Output file: `results/metrics.csv`

Command used:

`.venv/bin/python run_experiment.py --data-path data/raw/wiki-Vote.txt --k-min 5 --k-max 20 --seeds 42 43 44`

### Visualisation Generation

After running experiments, generate figures with:

`.venv/bin/python visualize_results.py --data-path data/raw/wiki-Vote.txt --metrics-csv results/metrics.csv --output-dir results/figures`

This script creates:

- `results/figures/degree_distribution.png`
- `results/figures/precision_at_k.png`

## Results

### Key Findings

- Common Neighbors is the strongest method across the K sweep.
- Performance decreases as K increases for all methods, which is expected because larger K includes lower-confidence candidates.
- The method ranking is stable across seeds and K values.
- Local-overlap signals (CN, Adamic/Adar) outperform Personalized PageRank in this dataset.

### Aggregate Performance Across K=5..20 (mean ± std over all K and seeds)

- **Common Neighbors:** **0.3138 ± 0.0773**
- **Adamic/Adar:** **0.3040 ± 0.0735**
- **Jaccard:** **0.2958 ± 0.0670**
- **Personalized PageRank:** **0.2849 ± 0.0655**

### Ranking (Best to Worst)

1. Common Neighbors
2. Adamic/Adar
3. Jaccard
4. Personalized PageRank

### Figure 1: Degree Distribution

Degree Distribution

The degree histogram is long-tailed: most users have low degree, while a small number of users have high degree. This is typical for social/trust networks and helps explain why local neighborhood overlap can be very predictive.

### Figure 2: Precision@K (K=5..20)

Precision at K

This figure shows how retrieval quality changes as K increases. It is useful for discussing trade-offs between strict top-rank accuracy (small K) and broader recall-oriented recommendation sets (larger K).

### Concept Diagram: Common Neighbors vs Personalized PageRank

```mermaid
flowchart LR
    subgraph CN["Common Neighbors intuition"]
        U1["Source: U"] --> X1["Shared neighbor X"]
        V1["Target: V"] --> X1
        X1 --> S1["Score increases via overlap count"]
    end

    subgraph PPR["Personalized PageRank intuition"]
        U2["Source: U (restart point)"] --> A2["Walk step 1"]
        A2 --> B2["Walk step 2"]
        B2 --> V2["Target: V"]
        U2 -. restart .-> U2
        V2 --> S2["Score from visit probability over many walks"]
    end
```

**Interpretation:** Common Neighbors uses immediate shared structure, while Personalized PageRank spreads influence through many multi-hop paths with periodic return to the source.

## Discussion

The strongest method is **Common Neighbors**, suggesting that local neighborhood overlap is the most effective signal for missing vote-link prediction in this network.

Although Personalized PageRank is designed to capture indirect influence paths (which conceptually matches GraphRAG motivation), its broader probability diffusion produced lower Precision@K across the tested K range in this setup.

A practical takeaway is that simple local graph heuristics are strong baselines and should be implemented before more complex diffusion-based models.

## Limitations

- Evaluation currently uses random split only (not temporal split)
- Candidate generation uses sampled negatives, which can affect absolute metric values
- Three seeds provide a baseline stability check, but more seeds would strengthen confidence

## Future Work

- Evaluate broader K ranges and compare stability bands per algorithm
- Add more seeds and report confidence intervals
- Tune Personalized PageRank hyperparameters (`alpha`, convergence tolerance)
- Compare additional directed neighbor definitions
- Explore hybrid scoring (e.g., weighted combination of CN + PPR)

## Conclusion

This project successfully implemented a simplified GraphRAG retrieval module as directed link prediction on the Wikipedia Vote Network. Across four algorithms, three seeds, and a K sweep from 5 to 20, Common Neighbors achieved the best overall Precision@K and showed stable ranking advantage over other methods. The findings indicate that local structural signals are highly effective for retrieval in this trust graph and provide a strong baseline for future graph-based retrieval systems.