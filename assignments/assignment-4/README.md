# Assignment 4: Context and Thinking Tokens in a Small LLM

Qwen3-0.6B support-ticket router: few-shot vs LoRA fine-tuning, position in a long inbox, and thinking mode.

Run on a Colab T4. Three small compatibility changes were needed (float16 instead of emulated bfloat16, a memory-efficient attention kernel with a smaller batch budget, and removing an incompatible `torchao`); they are listed in the note after cell 3 and do not change the experiment. All outputs are saved in the notebook.
