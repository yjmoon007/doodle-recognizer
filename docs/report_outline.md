# Report outline (~4 pages)

Write the text yourself; these are the headings and what to put under each.
Plots come from `runs/` after running the experiments.

1. **Introduction** (½ page): what the app does, why doodles are hard (same object drawn
   many ways, little detail, different sizes and positions).
2. **Data** (½ page): Quick, Draw! (citation + link), the 20 categories, split sizes,
   2-3 example drawings per class.
3. **Models and training** (¾ page): the 3 models (table with parameter counts),
   loss (cross-entropy), optimizer (Adam + one-cycle LR), augmentation, early stopping
   by best validation accuracy.
4. **Results** (1 page):
   - Experiment 1: `model_comparison.png`. Which model wins, by how much, and why
     (the CNN uses neighbouring pixels, weight sharing, pooling; MLP does not).
   - Experiment 2: `data_size.png`. How much data is enough?
   - Confusion matrix: which pairs get confused and why (look at `mistakes.png`).
   - Your own drawings (`doodle-eval-mine`): accuracy is probably lower than on the
     test set. Why? (different drawing style, canvas vs dataset preprocessing.)
5. **Web app** (¼ page): screenshot, how the preprocessing works and why it was needed.
6. **Using coding agents** (½ page, required): what you asked Claude to do, what worked,
   what you had to fix or understand yourself, impressions.
7. **Limitations and next steps** (¼ page): e.g. more categories, using stroke order
   (an RNN on the raw strokes), better preprocessing.

References: Quick, Draw! dataset; PyTorch; Gradio.
