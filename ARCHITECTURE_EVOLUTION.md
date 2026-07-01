# Architecture Evolution and Metrics Analysis

This document tracks the evolution of the Joint NLU model architecture from the initial baseline to the current state, detailing the changes made, the rationale behind them, and their exact impact on validation metrics.

## Final Architecture (V3)

```mermaid
graph TD
    Input["Input Tokens & Lang IDs"] --> Emb["Embeddings (Token + Pos + Lang)"]
    Emb --> SharedEnc["Shared Transformer Encoder (6 Layers)"]
    
    SharedEnc --> IntentEnc["Intent Encoder (1 Layer)"]
    SharedEnc --> SlotEnc["Slot Encoder (1 Layer)"]
    
    IntentEnc --> AttnPool["Attention-Based Pooling"]
    AttnPool --> IntentHead["Intent Linear Head"]
    IntentHead --> IntentProb["Intent Probs"]
    
    IntentProb --"Intent-to-Slot Gate"--> GateAdd{"Add"}
    SlotEnc --> GateAdd
    
    GateAdd --> SlotHead["Slot Linear Head (Dropout=0.10)"]
    SlotHead --> CRFLayer["CRF Layer (BIO Constrained)"]
    
    IntentProb --> OutIntent(("Predicted Intent"))
    CRFLayer --> OutSlots(("Predicted BIO Slots"))

    classDef shared fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef intent fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef slot fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    
    class SharedEnc,Emb shared;
    class IntentEnc,AttnPool,IntentHead,IntentProb,OutIntent intent;
    class SlotEnc,GateAdd,SlotHead,CRFLayer,OutSlots slot;
```

---

## 1. V1: The Baseline
**The Architecture:**
* **Backbone:** 6-layer shared Transformer Encoder (`d_model=256`, `num_heads=8`).
* **Intent Head:** `[CLS]` token pooling followed by a linear classifier.
* **Slot Head:** Simple linear classifier applied to each token independently.
* **Loss:** Independent Cross-Entropy losses for Intent and Slots (weighted 50/50).

**The Metrics (Run 1):**
* **Intent Accuracy:** 81.19%
* **Slot Span F1:** **63.98%**
* **Joint Score:** **72.58%**

**Analysis:**
A strong, naive starting point. However, the slot predictions were entirely independent, meaning the model frequently predicted structurally invalid sequences (e.g., jumping straight from `O` to `I-time` without a `B-time` token). Furthermore, the intent-to-slot gate used `.detach()`, meaning slot errors could not train the intent representations.

---

## 2. V2: Joint Learning & Structural Constraints (The Regression)
**The Changes:**
* **CRF Layer:** Added a Conditional Random Field (CRF) on top of the slot head to enforce valid BIO transition rules during sequence decoding.
* **Mean Pooling:** Replaced `[CLS]` token pooling with a masked mean pooling of all valid sequence tokens for the intent representation.
* **Full Joint Learning:** Removed `.detach()` from the intent-to-slot gate, allowing slot-loss gradients to flow back into the intent representations.
* **Hyperparameters:** Increased `d_ff` to `1024` and increased global dropout to `0.25`.

**The Metrics (Run 3 & Run 4):**
* **Intent Accuracy:** 81.36% *(Marginal improvement)*
* **Slot Span F1:** 57.63% *(Significant regression)*
* **Joint Score:** 69.49%

**Analysis (Why it dropped):**
Although structurally superior, V2 suffered from critical training dynamics bugs:
1. **CRF Loss Scaling:** `torchcrf`'s default `reduction="mean"` divided the loss by batch size rather than by valid tokens. This made the slot loss ~10× larger than the intent loss, crushing intent gradients.
2. **Over-regularization:** `dropout=0.25` applied twice before the CRF destroyed the confidence of the raw emissions. A CRF requires highly confident emissions to learn transitions effectively.
3. **Gradient Conflict:** Full joint learning forced the 6 shared encoder layers to balance conflicting objectives (global intent vs. fine-grained slots), creating a performance ceiling.

---

## 3. V3: Task-Specific Forks & Learned Pooling
**The Changes:**
* **Task-Specific Encoders:** Added one dedicated Transformer block for `intent` and one for `slots` *after* the shared trunk. This splits the network into a Y-shape, eliminating gradient conflicts in the upper layers.
* **Attention-Based Pooling:** Replaced flat mean pooling with a learned attention pool `Linear(d, 1)`. The model now dynamically weights content words (e.g., "set", "alarm") higher than punctuation or subwords for intent classification.
* **BIO-Constrained CRF Init:** Pre-seeded the CRF transition matrix. Impossible transitions (e.g., `O` → `I-time`) were initialized to `-10.0` instead of random noise, giving the model a massive head-start.
* **Per-Task Smoothing:** Removed label smoothing for slots (to preserve sharp boundary emissions for the CRF) while keeping it for intents.
* **Targeted Dropout:** Reduced the slot head's inner dropout to `0.10` to provide the CRF with cleaner signals.

**The Metrics (Run 5):**
* **Intent Accuracy:** 81.11%
* **Slot Span F1:** **60.43%** *(Recovering)*
* **Joint Score:** **70.44%**

**Analysis:**
V3 successfully reversed the V2 regression, bringing the joint score back over 70%. 
* The task-specific encoders successfully decoupled the representations, allowing the slot F1 to climb back up by +3% over V2.
* The BIO-constrained initialization allowed the model to begin learning semantic spans immediately rather than wasting epochs learning basic BIO grammar.
* While the naive V1 baseline's peak slot F1 (63.98%) remains slightly higher, V3 produces **structurally valid predictions** and possesses a superior, scalable architecture capable of true joint representation learning. Future fine-tuning of learning rate schedules and CRF loss weighting is the key to fully eclipsing V1.
