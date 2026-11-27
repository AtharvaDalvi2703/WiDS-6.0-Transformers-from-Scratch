# Transformers from Scratch: Build an English-to-Indian-Language Translator

**WiDS 6.0 · Analytics Club, IIT Bombay · Guided Project · 4 weeks · ~16 hrs/week**
Mentor: Atharva Dalvi ([@AtharvaDalvi2703](https://github.com/AtharvaDalvi2703))

In this project you'll build a neural machine translation system from scratch in PyTorch, going from RNNs and attention to a full Transformer, and train it to translate English into an Indian language of your choice.

> **Scope:** English → Indian language only (Hindi, Marathi, Tamil, Bengali, Telugu, etc.).

Reference implementation (mentor's own work): [English-to-Marathi Translation Transformer](https://github.com/AtharvaDalvi2703/English-to-Marathi-translation-Transformer)

---

## Roadmap

| Week | Theme | What you'll do |
|------|-------|----------------|
| 1 | Foundations, and why we need Transformers | PyTorch, NN refresher, RNNs/LSTMs, seq2seq, attention + 3 short experiments |
| 2 | The Transformer, end to end | Self-attention, multi-head attention, positional encoding, masking; then text representation, tokenization (BPE/SentencePiece), batching |
| 3 | Build and train your translator | Implement the full model, train on free Kaggle/Colab GPUs, greedy + beam search |
| 4 | Evaluate and understand your model | BLEU/chrF, error analysis, one small ablation, final report |

---

## Week 0 (optional): Primer

For anyone who needs to brush up on neural networks before we start.

- [3Blue1Brown: Neural Networks series](https://www.3blue1brown.com/topics/neural-networks): intuition for neurons, gradient descent and backprop
- [Andrej Karpathy: Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): first video (micrograd), builds backprop from scratch
- CampusX: *100 Days of Deep Learning* (YouTube), the early videos on perceptrons, MLPs and backpropagation

---

## Week 1: Foundations, and why we need Transformers

### Goals
By the end of this week you should be comfortable with PyTorch, understand how RNN-based seq2seq models translate, and be able to explain why attention (and eventually Transformers) became necessary.

### Learn
**PyTorch**
- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html): tensors, datasets/dataloaders, building a model, autograd, training loop

**RNNs and LSTMs**
- CampusX: *100 Days of Deep Learning*, the RNN and LSTM videos
- [Colah's blog: Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)

**Seq2seq and attention**
- CampusX: the encoder–decoder and attention mechanism videos
- [Jay Alammar: Visualizing a Neural Machine Translation Model (seq2seq with attention)](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/)
- [PyTorch tutorial: NLP from Scratch, Translation with a Sequence to Sequence Network and Attention](https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html)

**Reading (textbook)**
- [Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft)](https://web.stanford.edu/~jurafsky/slp3/): the chapter on RNNs and LSTMs

**Papers (skim; focus on the main idea)**
- [Sutskever et al., 2014: Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
- [Bahdanau et al., 2014: Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)

### Assignments
All three use a small toy "translation" task so models train in a few minutes, e.g. converting dates like `26 May 2006` → `2006-05-26`, or reversing a sequence of tokens.

**Assignment 1: PyTorch warm-up**
Build and train a small MLP classifier in PyTorch (any simple dataset). Write the training loop yourself: forward pass, loss, `backward()`, optimizer step.

**Assignment 2: The bottleneck problem**
Train an RNN/GRU encoder–decoder *without* attention on the toy task. Plot accuracy against input length. What happens on longer inputs, and why?

**Assignment 3: Attention to the rescue**
Add Bahdanau attention to the same model. Plot accuracy against length again and compare with Assignment 2. Then plot the attention weights as a heatmap for a few examples. Does the model "align" input and output tokens?

**Bonus: Why drop recurrence?**
Time a forward pass of your RNN encoder against a single `nn.MultiheadAttention` layer as sequence length grows (on GPU). What do you observe?

### Submission
Push your notebooks to your own GitHub repo in a folder `week1/`, with a short README answering:
1. Why does a plain seq2seq model struggle with long sentences?
2. How does attention fix this?
3. Why might we want to get rid of the RNN entirely?

---

## Weeks 2–4
Resources and assignments will be added before each week starts.
