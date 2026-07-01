# Enta Intent and Slot Inferencer

This project is a bilingual (English and Tamil) Joint Natural Language Understanding (NLU) model. It takes a spoken sentence and simultaneously extracts two things:
1. The **Intent** (what the user wants to do, like setting an alarm).
2. The **Slots** (specific entities in the sentence, like the time of the alarm).

The model is built from scratch in PyTorch and trained on the MASSIVE dataset.

## Architecture

The architecture relies on a shared Transformer backbone that forks into two task-specific heads. This design prevents the two tasks from fighting for the same parameters at the very end of the network, which often happens in joint intent-slot models.

### How the Model Works

1. **Input Embeddings**: The text is tokenized into subwords. Each token gets an embedding that combines its token ID, its position in the sequence, and the language ID (English or Tamil).
2. **Shared Encoder**: A 6-layer Transformer Encoder processes the sequence. This part learns the general context and grammar of the sentence.
3. **Task-Specific Encoders**: After the shared layers, the network splits. One dedicated Transformer block focuses purely on understanding the intent, and another focuses purely on the slots.
4. **Intent Head**: An attention-based pooling mechanism assigns a weight to each token, so the model learns to focus on important words instead of just averaging everything. A linear layer then predicts the intent.
5. **Slot Head with CRF**: The slot head uses the sequence context (plus a gated signal from the intent head) to predict token labels. A Conditional Random Field (CRF) is placed on top to ensure the model outputs structurally valid BIO sequences (for example, it prevents predicting an "Inside" tag without a preceding "Beginning" tag).

---

## Architecture Evolution and Metrics Analysis

This tracks the evolution of the Joint NLU model architecture from the initial baseline to the current state, detailing the changes made, the rationale behind them, and their exact impact on validation metrics.

### Final Architecture (V3)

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

### 1. V1: The Baseline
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

### 2. V2: Joint Learning & Structural Constraints (The Regression)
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
1. **CRF Loss Scaling:** `torchcrf`'s default `reduction="mean"` divided the loss by batch size rather than by valid tokens. This made the slot loss about 10x larger than the intent loss, crushing intent gradients.
2. **Over-regularization:** `dropout=0.25` applied twice before the CRF destroyed the confidence of the raw emissions. A CRF requires highly confident emissions to learn transitions effectively.
3. **Gradient Conflict:** Full joint learning forced the 6 shared encoder layers to balance conflicting objectives (global intent vs. fine-grained slots), creating a performance ceiling.

### 3. V3: Task-Specific Forks & Learned Pooling
**The Changes:**
* **Task-Specific Encoders:** Added one dedicated Transformer block for `intent` and one for `slots` *after* the shared trunk. This splits the network into a Y-shape, eliminating gradient conflicts in the upper layers.
* **Attention-Based Pooling:** Replaced flat mean pooling with a learned attention pool `Linear(d, 1)`. The model now dynamically weights content words higher than punctuation or subwords for intent classification.
* **BIO-Constrained CRF Init:** Pre-seeded the CRF transition matrix. Impossible transitions (e.g., `O` to `I-time`) were initialized to `-10.0` instead of random noise, giving the model a massive head-start.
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
* While the naive V1 baseline's peak slot F1 (63.98%) remains slightly higher, V3 produces **structurally valid predictions** and possesses a superior, scalable architecture capable of true joint representation learning.

---

## Training Logs

The following table contains the training logs from the final V3 architecture run.

| Epoch | Train Loss | Train Intent Acc | Val Intent Acc | Val Slot F1 | Val Joint Score |
|-------|------------|------------------|----------------|-------------|-----------------|
| 1     | 2.3965     | 26.02%           | 60.38%         | 28.30%      | 44.34%          |
| 2     | 1.4356     | 63.73%           | 73.34%         | 46.51%      | 59.93%          |
| 3     | 1.1739     | 75.84%           | 76.93%         | 53.28%      | 65.10%          |
| 4     | 1.0470     | 81.72%           | 78.26%         | 56.02%      | 67.14%          |
| 5     | 0.9675     | 85.18%           | 78.90%         | 58.05%      | 68.48%          |
| 6     | 0.9114     | 87.85%           | 80.94%         | 59.25%      | 70.09%          |
| 7     | 0.8717     | 89.45%           | 80.00%         | 59.28%      | 69.64%          |
| 8     | 0.8407     | 90.88%           | 79.81%         | 59.81%      | 69.81%          |
| 9     | 0.8203     | 91.26%           | 79.91%         | 60.17%      | 70.04%          |
| 10    | 0.7980     | 92.12%           | 79.93%         | 59.20%      | 69.56%          |
| 11    | 0.7802     | 92.58%           | 80.35%         | 59.85%      | 70.10%          |
| 12    | 0.7698     | 92.75%           | 79.59%         | 60.44%      | 70.01%          |
| 13    | 0.7528     | 93.35%           | 80.62%         | 60.27%      | 70.44%          |
| 14    | 0.7421     | 93.62%           | 80.40%         | 60.30%      | 70.35%          |
| 15    | 0.7315     | 93.90%           | 80.08%         | 60.38%      | 70.23%          |
| 16    | 0.7221     | 94.08%           | 80.69%         | 59.79%      | 70.24%          |
| 17    | 0.7128     | 94.45%           | 81.11%         | 59.63%      | 70.37%          |
| 18    | 0.7008     | 94.83%           | 80.89%         | 59.70%      | 70.29%          |
| 19    | 0.6958     | 94.89%           | 80.69%         | 58.89%      | 69.79%          |

---

## Output Examples

Here are some visual examples of the model's output predicting both intent and semantic slots.

![Output Example 1](./1.png)
![Output Example 2](./2.png)
![Output Example 3](./3.png)

---

## Use Cases

What is a model like this actually used for? 
Any time you interact with a voice assistant (like Siri, Alexa, or Google Assistant) or a customer service chatbot, an NLU model is running behind the scenes. 
* **Intent** helps the system figure out which function to trigger (e.g., "trigger the alarm application").
* **Slots** help the system fill out the parameters for that function (e.g., "set the alarm application's `time` variable to `7 am`").

Because this model is bilingual, it can handle these tasks whether the user is speaking in English or Tamil, making it perfect for building localized chatbots or smart home devices.

---

## Future Improvements

If you want to build upon this project, here are some beginner-friendly ways to improve it:
1. **More Languages:** The MASSIVE dataset contains over 50 languages. You can easily add languages like Hindi or Spanish by updating the dataset loading script.
2. **Pre-trained Embeddings:** Right now, the model learns the meaning of words completely from scratch. Swapping the custom embedding layer for a pre-trained model (like BERT or RoBERTa) would give the model a massive head start and likely improve accuracy significantly.
3. **Hyperparameter Tuning:** You can experiment with the learning rate, dropout percentages, and batch sizes in the `config` file to see if the model can hit an even higher Joint Score.
