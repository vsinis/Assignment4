import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import cv2
    from pathlib import Path

    return Path, cv2, mo, np, plt


@app.cell
def _(mo):
    mo.md("""
    # Assignment 4: Content-based image retrieval

    Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)
    """)


@app.cell
def _(mo):
    mo.md("""
    ## Setup: data

    The images are the Caltech-101 dataset, in `data/101_ObjectCategories/` with
    one folder per category. `python download_data.py` fetches them.
    """)


@app.cell
def _(Path, cv2):
    DATA_DIR = Path(__file__).parent / "data" / "101_ObjectCategories"
    FIG_DIR = Path(__file__).parent / "figures"


    def image_paths(category):
        """Return the sorted image paths of a category."""
        paths = sorted((DATA_DIR / category).glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(
                f"No images for {category!r} in {DATA_DIR}; run python download_data.py"
            )
        return paths


    def load_gray(path):
        """Load an image as 8-bit grayscale, the input OpenCV's SIFT expects."""
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        return image

    return FIG_DIR, image_paths, load_gray


@app.cell
def _(mo):
    mo.md("""
    ## 1. Categories and train/test split

    Start with 4 to 5 categories and about 10 training images each, then extend to around 20 categories. Training and test sets have equal size and share no image.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. Codebook generation

    Extract SIFT descriptors from the training images, concatenate them with one descriptor per row, and run k-means on a subset. Try a few values of k: 200 to 500 for about 5 categories, 500 to 2000 for more. Then assign each training descriptor to its closest centre and form the bag of words of each training image.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. Indexing

    For each test image: SIFT descriptors, closest codebook centre, word histogram. Build and save a table with the file name, the true category, training or test set, and the bag of words of every image; the retrieval experiments reuse it.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Retrieving: similarity measures

    Some of: common words, tf-idf similarity, Bhattacharyya distance or Kullback-Leibler divergence. Argue for the choice or report how the results differ.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. Experiment 1: retrieving training images

    The queries are the training images. Report the mean reciprocal rank and how often, in percent, the correct category is in the top 3.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Experiment 2: classifying test images

    The queries are the test images; otherwise the same as experiment 1, with the same two measures.
    """)


@app.cell
def _():
    # TODO
    return


if __name__ == "__main__":
    app.run()
