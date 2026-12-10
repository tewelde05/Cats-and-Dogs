# Dogs vs. Cats Classification

**CSCN8010 · Machine Learning Frameworks**  
**Author:** Senay Teweldebrhan

This assignment compares a custom convolutional neural network (CNN) trained from scratch with an ImageNet-pretrained VGG16 model. The notebook includes exploratory data analysis, validation curves, test metrics, and examples of misclassified images.

## Notebook and results

Open [Dogs_vs_Cats_MLF_Reviewed.ipynb](Dogs_vs_Cats_MLF_Reviewed.ipynb) to view the code, explanations, and saved outputs.

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN | 70.4% | 0.704 |
| Fine-tuned VGG16 | 96.4% | 0.964 |

VGG16 improved test accuracy by 26.0 percentage points on the same 2,000 test images. Both models used the checkpoints with the lowest validation loss in their respective training stages.

## Reproduce the run

1. Download `kagglecatsanddogs_5340.zip` from the [Microsoft Download Center](https://www.microsoft.com/en-us/download/details.aspx?id=54765). Extract it so `data/PetImages/` contains the `Cat/` and `Dog/` folders, or update `DATA_DIR` to point to your extracted `PetImages` folder.
2. Install the dependencies in the Python environment you use for the notebook.

   ```bash
   python -m pip install ipykernel tensorflow numpy pandas matplotlib pillow scikit-learn
   ```

3. Open the notebook in Jupyter and run the cells in order from the repository folder. The first VGG16 run downloads the ImageNet weights, and training writes the model checkpoints to `checkpoints/`.

The notebook uses 5,000 images following the class split from notebook 05A. It assigns 2,000 images to training, 1,000 to validation, and 2,000 to testing. In this run, unreadable training image `Cat/666.jpg` was replaced with `Cat/2500.jpg` from outside the original split ranges.
