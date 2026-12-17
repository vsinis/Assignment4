import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import cv2
    from pathlib import Path
    import random
    from scipy.cluster.vq import kmeans, vq

    return Path, cv2, kmeans, mo, np, plt, random, vq


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Assignment 4: Content-based image retrieval

    Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)
    """)


@app.cell(hide_code=True)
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

    return DATA_DIR, FIG_DIR, image_paths, load_gray


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Setup: settings

    All numbers of the pipeline are set here: the random seed, the number of categories and images, the size of the descriptor subset, and the values of k to compare. To extend the experiment, for example to 20 categories, change them only in this cell.
    """)


@app.cell
def _():
    # Settings (change the numbers of the pipeline only here)
    SEED = 42 # fixed seed, so that every random selection is reproducible
    N_CATEGORIES = 5 # number of categories; will be extended to 20 later
    IMAGES_PER_SET = 10 # images per category in the train set and also in the test set
    SUBSET_SIZE = 10000 # number of training descriptors used for k-means, to reduce the computation time
    K_VALUES = [200, 250, 300, 350, 400, 450, 500] # numbers of visual words to compare; 500 to 2000 for 20 categories
    KMEANS_RUNS = 5 # k-means runs per k, the run with the lowest distortion is kept
    return (
        IMAGES_PER_SET,
        KMEANS_RUNS,
        K_VALUES,
        N_CATEGORIES,
        SEED,
        SUBSET_SIZE,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Categories and train/test split

    Start with 4 to 5 categories and about 10 training images each, then extend to around 20 categories. Training and test sets have equal size and share no image.
    """)


@app.cell
def _(
    DATA_DIR,
    IMAGES_PER_SET,
    N_CATEGORIES,
    SEED,
    image_paths,
    load_gray,
    random,
):
    # Category listing
    categories = []
    for _category in sorted(DATA_DIR.iterdir()): # looping through the sorted folders in the DATA_DIR
        if _category.is_dir() and _category.name != "BACKGROUND_Google": # only folders, without the background folder
            categories.append(_category.name) # add the category name to the list

    # Random category selection
    _rng = random.Random(SEED) # random generator with a fixed seed for the categories and images
    picture_categories = _rng.sample(categories, N_CATEGORIES)

    # Train and test split
    train_images = [] # one tuple (path, label, image) per training image
    test_images = [] # one tuple (path, label, image) per test image

    for _category in picture_categories: # looping through the selected categories
        _selected = _rng.sample(image_paths(_category), 2 * IMAGES_PER_SET) # randomly selecting the image paths for both sets
        for _path in _selected[:IMAGES_PER_SET]: # the first half goes into the train set
            train_images.append((_path, _category, load_gray(_path))) # add the path, label and grayscale image
        for _path in _selected[IMAGES_PER_SET:]: # the second half goes into the test set
            test_images.append((_path, _category, load_gray(_path))) # add the path, label and grayscale image
    return picture_categories, test_images, train_images


@app.cell
def _(
    FIG_DIR,
    IMAGES_PER_SET,
    picture_categories,
    plt,
    test_images,
    train_images,
):
    # Dataset overview
    print(f"Number of Categories: {len(picture_categories)} | Category Names: {picture_categories}")
    print(f"Training images: {len(train_images)}, test images: {len(test_images)}")

    # Example images (one per category, at most 5)
    _examples = train_images[::IMAGES_PER_SET][:5] # the first training image of each category, at most 5
    examples_fig, _axes = plt.subplots(1, 5, figsize=(12, 3))
    for _ax, (_path, _label, _image) in zip(_axes, _examples): # looping through the plots and images together
        _ax.imshow(_image, cmap="gray", vmin=0, vmax=255) # show the image in grayscale
        _ax.set_title(_label) # label as the title
        _ax.axis("off") # hide the axis ticks
    examples_fig.tight_layout()
    examples_fig.savefig(FIG_DIR / "example_images.png", dpi=200) # save the figure for the report
    examples_fig


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Codebook generation

    Extract SIFT descriptors from the training images, concatenate them with one descriptor per row, and run k-means on a subset. Try a few values of k: 200 to 500 for about 5 categories, 500 to 2000 for more. Then assign each training descriptor to its closest centre and form the bag of words of each training image.
    """)


@app.cell
def _(cv2, np, vq):
    # Functions (also needed for the test images in the indexing section)
    sift = cv2.SIFT_create() # creating a sift object

    # SIFT descriptor extraction for one image
    def extract_descriptors(image):
        keypoints, descriptors = sift.detectAndCompute(image, None) # None: search the whole image and not just a specific mask
        if descriptors is None: # some OpenCV versions return None if no keypoints are found
            return np.zeros((0, 128), dtype=np.float32) # empty descriptor matrix, so that np.vstack still works
        return descriptors # the keypoints (position, orientation and scale) are ignored

    # Bag of words creation for one image
    def bag_of_words(descriptors, codebook):
        words, _distances = vq(descriptors, codebook) # assign each descriptor to its closest visual word
        histogram = np.bincount(words, minlength=len(codebook)) # count how often each visual word occurs in the image
        return histogram

    return bag_of_words, extract_descriptors


@app.cell
def _(SEED, SUBSET_SIZE, extract_descriptors, np, train_images):
    # SIFT descriptor extraction for all training images
    image_descriptors = [] # one descriptor matrix per training image, in the same order as train_images
    for _path, _label, _image in train_images: # looping through the training images
        _descriptors = extract_descriptors(_image) # SIFT descriptors of this image
        image_descriptors.append(_descriptors) # add them to the list

    # Descriptor matrix (one descriptor per row)
    train_descriptors = np.vstack(image_descriptors)

    # Random descriptor subset for k-means
    _rng = np.random.default_rng(SEED) # random generator with a fixed seed for the descriptors
    _size = min(SUBSET_SIZE, len(train_descriptors)) # we can not select more descriptors than we have
    _rows = _rng.choice(len(train_descriptors), _size, replace=False) # random row numbers, no row is selected twice
    subset = train_descriptors[_rows] # picking the descriptors at those row numbers

    print(f"All training descriptors: {train_descriptors.shape} | Subset for k-means: {subset.shape}")
    return image_descriptors, subset


@app.cell
def _(
    KMEANS_RUNS,
    K_VALUES,
    SEED,
    bag_of_words,
    image_descriptors,
    kmeans,
    np,
    subset,
):
    # Codebook generation and histogram building for each k
    codebooks = {} # one codebook per k, e.g. codebooks[200]
    distortions = {} # one distortion per k
    histograms = {} # one histogram matrix per k, with the bags of words of all training images

    for _k in K_VALUES: # looping through the different numbers of visual words

        # Codebook generation
        # k-means groups similar descriptors, the cluster centers form the codebook (vocabulary)
        # it is run several times with different initial means and keeps the lowest distortion, to avoid local minima
        _codebook, _distortion = kmeans(subset, _k, iter=KMEANS_RUNS, seed=SEED)
        assert len(_codebook) == _k # kmeans drops empty clusters, so check that we really got k visual words

        # Histogram building (one bag of words per training image)
        _image_histograms = []
        for _descriptors in image_descriptors: # looping through the descriptors of each training image
            _histogram = bag_of_words(_descriptors, _codebook) # count the visual words of this image
            _image_histograms.append(_histogram) # add the histogram to the list

        # Saving the results
        codebooks[_k] = _codebook
        distortions[_k] = _distortion
        histograms[_k] = np.vstack(_image_histograms) # one row per training image, one column per visual word

        # Check: the sum should be equal to the number of training descriptors
        print(f"k: {_k} | Distortion: {_distortion:.1f} | Histograms: {histograms[_k].shape} | Sum: {histograms[_k].sum()}")
    return distortions, histograms


@app.cell
def _(FIG_DIR, K_VALUES, distortions, plt):
    # Distortion plot (how well the visual words fit the descriptors for each k)
    distortion_fig, _ax = plt.subplots(figsize=(6, 3.5))
    _values = [] # distortions in the same order as K_VALUES
    for _k in K_VALUES:
        _values.append(distortions[_k])
    _ax.plot(K_VALUES, _values, marker="o", markersize=8, linewidth=2, color="#257de0")
    _ax.set_xlabel("Number of visual words k")
    _ax.set_ylabel("Distortion (average distance\nto the closest visual word)")
    _ax.set_title("Distortion decreases smoothly with k")
    _ax.grid(alpha=0.3) # light grid in the background
    _ax.spines[["top", "right"]].set_visible(False) # hide the frame at the top and right
    distortion_fig.tight_layout()
    distortion_fig.savefig(FIG_DIR / "distortion.png", dpi=200) # save the figure for the report
    distortion_fig


@app.cell
def _(FIG_DIR, IMAGES_PER_SET, K_VALUES, histograms, plt, train_images):
    # Histogram plot (bags of words of two training images from different categories)
    _k = K_VALUES[0] # use the smallest codebook, so that the bars are still readable
    _image_numbers = [0, 2 * IMAGES_PER_SET] # first training image of the first and of the third category

    histogram_fig, _axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, sharey=True)
    for _ax, _number in zip(_axes, _image_numbers): # one plot per image
        _path, _label, _image = train_images[_number]
        _histogram = histograms[_k][_number]
        _frequency = 100 * _histogram / _histogram.sum() # in percent, because the images have different numbers of descriptors
        _ax.bar(range(_k), _frequency, color="#257de0")
        _ax.set_title(f"{_label} ({_histogram.sum()} descriptors)", loc="left")
        _ax.set_ylabel("Frequency (%)")
        _ax.spines[["top", "right"]].set_visible(False) # hide the frame at the top and right
    _axes[1].set_xlabel("Visual word number")
    histogram_fig.tight_layout()
    histogram_fig.savefig(FIG_DIR / "histograms.png", dpi=200) # save the figure for the report
    histogram_fig


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Indexing

    For each test image: SIFT descriptors, closest codebook centre, word histogram. Build and save a table with the file name, the true category, training or test set, and the bag of words of every image; the retrieval experiments reuse it.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Retrieving: similarity measures

    Some of: common words, tf-idf similarity, Bhattacharyya distance or Kullback-Leibler divergence. Argue for the choice or report how the results differ.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Experiment 1: retrieving training images

    The queries are the training images. Report the mean reciprocal rank and how often, in percent, the correct category is in the top 3.
    """)


@app.cell
def _():
    # TODO
    return


@app.cell(hide_code=True)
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
