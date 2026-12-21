import marimo

__generated_with = "0.25.2"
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
    import csv

    return Path, csv, cv2, kmeans, mo, np, plt, random, vq


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Assignment 4: Content-based image retrieval

    Christian Ainis (bwp179), Valerio Siniscalco (tdz504), Pavel Dohnal (gbd830), Lennart Moritz Reh (rqj141)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Setup: data

    The images are the Caltech-101 dataset, in `data/101_ObjectCategories/` with
    one folder per category. `python download_data.py` fetches them.
    """)
    return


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
    return


@app.cell
def _():
    # Settings of the pipeline
    SEED = 42 # fixed seed to make every random selection reproducible
    N_CATEGORIES = 20 # number of categories and 5 for the small version
    IMAGES_PER_SET = 10 # images per category in each set
    SUBSET_SIZE = 50000 # number of descriptors for k-means and 10000 for 5 categories
    K_VALUES = [500, 1000, 1500, 2000] # numbers of visual words to compare and 200 to 500 for 5 categories
    KMEANS_RUNS = 5 # k-means runs per k where the best run is kept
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
    return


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
    # the folder order can differ between computers so sorting keeps the random selection the same
    for _category in sorted(DATA_DIR.iterdir()): # looping through the sorted category folders
        if _category.is_dir() and _category.name != "BACKGROUND_Google": # only folders without the background folder
            categories.append(_category.name) # add the category name to the list

    # Random category selection
    _rng = random.Random(SEED) # random generator with the fixed seed
    picture_categories = _rng.sample(categories, N_CATEGORIES)

    # Train and test split
    train_images = [] # path and label and image of each training image
    test_images = [] # path and label and image of each test image

    for _category in picture_categories: # looping through the selected categories
        # both sets come from one draw without repeats so no image can be in both sets
        _selected = _rng.sample(image_paths(_category), 2 * IMAGES_PER_SET) # randomly selecting the images for both sets
        for _path in _selected[:IMAGES_PER_SET]: # the first half goes into the train set
            train_images.append((_path, _category, load_gray(_path))) # add the image with its path and label
        for _path in _selected[IMAGES_PER_SET:]: # the second half goes into the test set
            test_images.append((_path, _category, load_gray(_path))) # add the image with its path and label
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

    # Example images
    # the images are stored category by category so this step size jumps to the next category
    _examples = train_images[::IMAGES_PER_SET][:5] # first training image of the first 5 categories
    examples_fig, _axes = plt.subplots(1, 5, figsize=(12, 3))
    for _ax, (_path, _label, _image) in zip(_axes, _examples): # one image per plot
        _ax.imshow(_image, cmap="gray", vmin=0, vmax=255) # show the image in grayscale
        _ax.set_title(_label) # label as the title
        _ax.axis("off") # hide the axis ticks
    examples_fig.tight_layout()
    examples_fig.savefig(FIG_DIR / "example_images.png", dpi=200) # save the figure for the report
    examples_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Codebook generation

    Extract SIFT descriptors from the training images, concatenate them with one descriptor per row, and run k-means on a subset. Try a few values of k: 200 to 500 for about 5 categories, 500 to 2000 for more. Then assign each training descriptor to its closest centre and form the bag of words of each training image.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 2.1 SIFT descriptors
    """)
    return


@app.cell
def _(cv2, np):
    # Function for the training and test images
    sift = cv2.SIFT_create() # creating a sift object

    # SIFT descriptor extraction for one image
    def extract_descriptors(image):
        keypoints, descriptors = sift.detectAndCompute(image, None) # None means that the whole image is searched
        if descriptors is None: # no keypoints were found
            return np.zeros((0, 128), dtype=np.float32) # empty matrix so that stacking still works
        return descriptors # position and orientation and scale are ignored

    return extract_descriptors, sift


@app.cell
def _(FIG_DIR, cv2, plt, sift, train_images):
    # Keypoint drawing for one image
    def display_keypoints(image):
        kp = sift.detect(image, None) # find the keypoints of the image
        img = cv2.drawKeypoints(image, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS) # draw a circle with size and orientation for each keypoint
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # change the color order from OpenCV to matplotlib
        return img, len(kp) # the drawn image and the number of keypoints


    # Keypoint plot
    keypoints_fig, _axes = plt.subplots(1, 2, figsize=(10, 4))
    _image_numbers = [20,10] # first training image of Motorbikes and brontosaurus

    for _ax, _number in zip(_axes, _image_numbers): # one image per plot
        _path, _label, _image = train_images[_number]
        _drawn, _n_keypoints = display_keypoints(_image) # draw the keypoints and count them
        _ax.imshow(_drawn)
        _ax.set_title(_label) # category as the title
        _ax.set_xlabel(f"{_n_keypoints} keypoints") # number of keypoints below the image
        _ax.set_xticks([]) # hide the tick marks
        _ax.set_yticks([])

    keypoints_fig.suptitle("Detected SIFT keypoints in two example training images", fontweight="bold")
    keypoints_fig.tight_layout()
    keypoints_fig.savefig(FIG_DIR / "keypoints.png", dpi=200) # save the figure for the report
    keypoints_fig
    return


@app.cell
def _(SEED, SUBSET_SIZE, extract_descriptors, np, train_images):
    # SIFT descriptor extraction for all training images
    # the descriptors are also kept per image because each image gets its own histogram later
    image_descriptors = [] # one descriptor matrix per image in the order of train_images
    for _path, _label, _image in train_images: # looping through the training images
        _descriptors = extract_descriptors(_image) # SIFT descriptors of this image
        image_descriptors.append(_descriptors) # add them to the list

    # Descriptor matrix with one descriptor per row
    # k-means does not need to know which image a descriptor comes from so all of them go into one matrix
    train_descriptors = np.vstack(image_descriptors)

    # Random descriptor subset for k-means
    _rng = np.random.default_rng(SEED) # random generator with the fixed seed
    _size = min(SUBSET_SIZE, len(train_descriptors)) # not more descriptors than available
    # a random choice covers all categories while the first rows would miss the last ones
    _rows = _rng.choice(len(train_descriptors), _size, replace=False) # random row numbers without duplicates
    subset = train_descriptors[_rows] # descriptors at the selected row numbers

    print(f"All training descriptors: {train_descriptors.shape} | Subset for k-means: {subset.shape}")
    return image_descriptors, subset, train_descriptors


@app.cell
def _(
    FIG_DIR,
    image_descriptors,
    picture_categories,
    plt,
    train_descriptors,
    train_images,
):
    # Descriptors per category
    descriptors_per_category = {} # number of descriptors for each category

    # Counting the descriptors
    for _cateory in picture_categories:
        descriptors_per_category[_cateory] = 0 # every category starts at zero

    for (_path, _lable, _image), _descriptors in zip(train_images, image_descriptors):
        descriptors_per_category[_lable] += len(_descriptors) # add the descriptors of this image to its category

    # Descriptor plot
    _counts = [] # descriptor counts in the order of picture_categories
    for _category in picture_categories:
        _counts.append(descriptors_per_category.get(_category, 0)) # zero if the category is missing

    _height = 1 + 0.35 * len(picture_categories) # more categories need a taller figure
    descriptors_fig, _ax = plt.subplots(figsize=(7, _height))
    _bars = _ax.barh(picture_categories, _counts, color="#257de0") # horizontal bars so that the names do not overlap
    _ax.invert_yaxis() # first category at the top
    _percentages = [] # share of all training descriptors shown next to each bar
    for _count in _counts:
        _percentages.append(f"{100 * _count / len(train_descriptors):.0f}%")
    _ax.bar_label(_bars, labels=_percentages, padding=3)
    _ax.set_xlabel("Number of SIFT descriptors")
    _ax.set_title("Training descriptors per category", fontweight="bold")
    _ax.spines[["top", "right"]].set_visible(False) # hide the top and right frame
    descriptors_fig.tight_layout()
    descriptors_fig.savefig(FIG_DIR / "descriptors_per_category.png", dpi=200) # save the figure for the report
    descriptors_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 2.2 Codebooks
    """)
    return


@app.cell
def _(KMEANS_RUNS, K_VALUES, SEED, kmeans, subset):
    # Codebook generation for each k
    codebooks = {} # one codebook per k
    distortions = {} # one distortion per k

    # only training descriptors are used so that the test images stay unseen
    for _k in K_VALUES: # looping through the different numbers of visual words

        # k-means groups similar descriptors and the cluster centers are the visual words
        # several runs with different starting points avoid a bad local minimum
        _codebook, _distortion = kmeans(subset, _k, iter=KMEANS_RUNS, seed=SEED)
        # k-means can drop empty clusters and then the codebook would be too small
        assert len(_codebook) == _k # check that no visual word is missing

        # Saving the results
        codebooks[_k] = _codebook
        distortions[_k] = _distortion

        print(f"k: {_k} | Codebook: {_codebook.shape} | Distortion: {_distortion:.1f}")
    return codebooks, distortions


@app.cell
def _(FIG_DIR, K_VALUES, distortions, plt):
    # Distortion plot
    distortion_fig, _ax = plt.subplots(figsize=(6, 3.5))
    _values = [] # distortions in the order of K_VALUES
    for _k in K_VALUES:
        _values.append(distortions[_k])
    _ax.plot(K_VALUES, _values, marker="o", markersize=8, linewidth=2, color="#257de0")
    _ax.set_xlabel("Number of visual words k")
    _ax.set_ylabel("Distortion (average distance\nto the closest visual word)")
    _ax.set_title("Distortion for different numbers of visual words", fontweight="bold")
    _ax.grid(alpha=0.3) # light grid in the background
    _ax.spines[["top", "right"]].set_visible(False) # hide the top and right frame
    distortion_fig.tight_layout()
    distortion_fig.savefig(FIG_DIR / "distortion.png", dpi=200) # save the figure for the report
    distortion_fig
    return


@app.cell
def _(
    FIG_DIR,
    K_VALUES,
    codebooks,
    cv2,
    np,
    plt,
    sift,
    train_descriptors,
    train_images,
    vq,
):
    # Visual word plot
    _k = K_VALUES[0] # smallest codebook
    _n_words = 4 # number of rows
    _n_patches = 8 # number of patches per row
    _patch_size = 64 # every patch is resized to this size in pixels

    # Collecting the image and the keypoint of every training descriptor
    # a descriptor does not store its position so SIFT runs again to get the keypoints
    patch_sources = []
    for _path, _category, _image in train_images:
        _keypoints, _descriptors = sift.detectAndCompute(_image, None)
        for _keypoint in _keypoints:
            patch_sources.append((_image, _keypoint)) # same order as train_descriptors

    # Finding the closest visual word of every descriptor
    # a small distance means that the descriptor is a typical example of its word
    _words, _distances = vq(train_descriptors, codebooks[_k])

    # Choosing the most frequent visual words
    _word_counts = np.bincount(_words, minlength=_k)
    # argsort sorts from small to large so the order is reversed to get the largest counts first
    _chosen_words = np.argsort(_word_counts)[::-1][:_n_words]

    # Drawing one row per visual word
    visual_words_fig, _axes = plt.subplots(_n_words, _n_patches, figsize=(8, 4.8))
    for _row, _word in enumerate(_chosen_words):
        _members = np.where(_words == _word)[0] # all descriptors of this word
        # the closest descriptors show best what the word stands for
        _members = _members[np.argsort(_distances[_members])] # closest descriptors first

        _column = 0
        for _member in _members:
            if _column == _n_patches:
                break # the row is full

            # Cutting out the square that SIFT describes
            _image, _keypoint = patch_sources[_member]
            _x = int(round(_keypoint.pt[0]))
            _y = int(round(_keypoint.pt[1]))
            _half = int(round(3 * _keypoint.size)) # SIFT looks at about three times the keypoint size in each direction
            _height, _width = _image.shape
            if _x < _half or _y < _half or _x + _half > _width or _y + _half > _height:
                continue # skip patches that cross the image border
            # rows come first in an image array so y is used before x
            _patch = _image[_y - _half:_y + _half, _x - _half:_x + _half]
            # keypoints have different sizes so all patches are scaled to the same size
            _patch = cv2.resize(_patch, (_patch_size, _patch_size))

            _axes[_row, _column].imshow(_patch, cmap="gray")
            _column += 1

        _axes[_row, 0].set_ylabel(f"Word {_word}")

    for _ax in _axes.flat:
        _ax.set_xticks([]) # no axis numbers on the patches
        _ax.set_yticks([])

    visual_words_fig.suptitle("Training patches closest to four visual words", fontweight="bold")
    visual_words_fig.tight_layout()
    visual_words_fig.savefig(FIG_DIR / "visual_words.png", dpi=200) # save the figure for the report
    visual_words_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 2.3 Bag of words
    """)
    return


@app.cell
def _(np, vq):
    # Function for the training and test images
    # Bag of words creation for one image
    def bag_of_words(descriptors, codebook):
        # the order and position of the words are lost and only their counts are kept
        words, _distances = vq(descriptors, codebook) # assign each descriptor to its closest visual word
        # minlength also counts words that do not occur so every histogram has the same length and can be compared
        histogram = np.bincount(words, minlength=len(codebook)) # count how often each visual word occurs in the image
        return histogram

    return (bag_of_words,)


@app.cell
def _(K_VALUES, bag_of_words, codebooks, image_descriptors, np):
    # Histogram building for each k
    histograms = {} # one histogram matrix per k

    for _k in K_VALUES: # looping through the different numbers of visual words
        _image_histograms = []
        # all descriptors are used here and not only the subset because the histogram should describe the whole image
        for _descriptors in image_descriptors: # looping through the descriptors of each training image
            _histogram = bag_of_words(_descriptors, codebooks[_k]) # count the visual words of this image
            _image_histograms.append(_histogram) # add the histogram to the list

        histograms[_k] = np.vstack(_image_histograms) # one row per image and one column per visual word

        # the sum should be the number of training descriptors
        print(f"k: {_k} | Histograms: {histograms[_k].shape} | Sum: {histograms[_k].sum()}")
    return (histograms,)


@app.cell
def _(FIG_DIR, IMAGES_PER_SET, K_VALUES, histograms, plt, train_images):
    # Histogram plot of two images from different categories
    _k = K_VALUES[0] # smallest codebook to keep the bars readable
    _image_numbers = [0, 2 * IMAGES_PER_SET] # first training image of the first and third category

    histogram_fig, _axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, sharey=True)
    for _ax, _number in zip(_axes, _image_numbers): # one plot per image
        _path, _label, _image = train_images[_number]
        _histogram = histograms[_k][_number]
        _frequency = 100 * _histogram / _histogram.sum() # in percent because the number of descriptors differs per image
        _ax.bar(range(_k), _frequency, color="#257de0")
        _ax.set_title(f"{_label} ({_histogram.sum()} descriptors)", loc="left")
        _ax.set_ylabel("Frequency (%)")
        _ax.spines[["top", "right"]].set_visible(False) # hide the top and right frame
    _axes[1].set_xlabel("Visual word number")
    histogram_fig.tight_layout()
    histogram_fig.savefig(FIG_DIR / "histograms.png", dpi=200) # save the figure for the report
    histogram_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Indexing

    For each test image: SIFT descriptors, closest codebook centre, word histogram. Build and save a table with the file name, the true category, training or test set, and the bag of words of every image; the retrieval experiments reuse it.
    """)
    return


@app.cell
def _(
    DATA_DIR,
    K_VALUES,
    Path,
    bag_of_words,
    codebooks,
    csv,
    extract_descriptors,
    histograms,
    np,
    test_images,
    train_images,
):
    # Extract SIFT descriptors from all test images.
    # We only need to do this once, since the descriptors are independent of the codebook size.
    test_descriptors = []

    for _path, _category, _image in test_images:
        _descriptors = extract_descriptors(_image)
        test_descriptors.append(_descriptors)

    # Create an index for each codebook size.
    # Each index contains both training and test images.
    index_tables = {}
    test_histograms = {}

    for _k in K_VALUES:

        # Convert the SIFT descriptors of each test image into a Bag-of-Visual-Words histogram.
        _image_histograms = []

        for _descriptors in test_descriptors:
            _histogram = bag_of_words(
                _descriptors, codebooks[_k]
            )
            _image_histograms.append(_histogram)

        # Store the test histograms for later retrieval.
        test_histograms[_k] = np.vstack(_image_histograms)

        # Combine the training and test histograms.
        # The training histograms have already been calculated during codebook generation.
        _all_histograms = np.vstack((
            histograms[_k],
            test_histograms[_k]
        ))

        # Create metadata for all images.
        _metadata = []
        for _path, _category, _image in train_images:
            _metadata.append({
                "filename": str(_path.relative_to(DATA_DIR)),
                "category": _category,
                "split": "train"
            })
        for _path, _category, _image in test_images:
            _metadata.append({
                "filename": str(_path.relative_to(DATA_DIR)),
                "category": _category,
                "split": "test"
            })

        # Combine the metadata and BoW histograms into one index.
        index_tables[_k] = {
            "metadata": _metadata,
            "histograms": _all_histograms
        }

        # Print the dimensions of the resulting index.
        print(
            f"k={_k}: {_all_histograms.shape} "
            f"| Train: {len(train_images)} "
            f"| Test: {len(test_images)}"
        )

    # Save the complete indexes as CSV files for later use.
    OUTPUT_DIR = Path(__file__).parent / "results"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for _k in K_VALUES:
        # Create a CSV file for the current codebook size.
        _output_file = OUTPUT_DIR / f"index_k{_k}.csv"
        # Define the column names: metadata followed by visual words.
        _header = (
            ["filename", "category", "split"]
            + [f"word_{i}" for i in range(_k)]
        )
        with open(_output_file, "w", newline="") as _file:
            _writer = csv.writer(_file)

            # Write the column names.
            _writer.writerow(_header)
            # Write metadata and the corresponding BoW histogram together in the same row for each image.
            for _metadata, _histogram in zip(
                index_tables[_k]["metadata"],
                index_tables[_k]["histograms"]
            ):
                _writer.writerow([
                    _metadata["filename"],
                    _metadata["category"],
                    _metadata["split"],
                    *_histogram
                ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Indexing implementation

    After generating the codebooks, we index both the training and test images using the Bag-of-Visual-Words representation.

    First, SIFT descriptors are extracted from each test image and assigned to the nearest visual words using the previously generated codebooks. This produces a BoW histogram for each test image, while the training histograms are reused from the codebook generation step.

    The training and test histograms are then combined with their corresponding metadata (filename, category, and split) to create a complete index for each codebook size.

    Each index is saved as a CSV file in the `results/` directory. Each file contains 400 images (200 training and 200 test images), with three metadata columns followed by one column per visual word. The histogram values represent the number of local SIFT descriptors assigned to each visual word.

    The final shapes of the output CSV is (401 x k+3) due to +1 header row, and +3 columns about metadata (filename, category, split).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Retrieving: similarity measures

    Some of: common words, tf-idf similarity, Bhattacharyya distance or Kullback-Leibler divergence. Argue for the choice or report how the results differ.
    """)
    return


@app.cell
def _(K_VALUES, histograms, np, train_images):
    # Calculate IDF weights for each codebook size.
    # Only training images are used to avoid information leakage from the test set.
    idf_weights = {}

    for _k in K_VALUES:
        # Count how many training images contain each visual word.
        _document_frequency = np.count_nonzero(
            histograms[_k] > 0, axis=0
        )
        # Number of training images.
        _n_documents = len(train_images)
        # Calculate inverse document frequency with smoothing.
        _idf = np.log(
            (_n_documents + 1) / (_document_frequency + 1)
        ) + 1
        idf_weights[_k] = _idf

    # 1. Common words similarity (using histogram intersection).
    def common_words_similarity(query_histogram, gallery_histograms):

        # Normalize histograms so images with more SIFT descriptors do not automatically receive higher similarity scores.
        _query_sum = query_histogram.sum()
        _gallery_sums = gallery_histograms.sum(axis=1)

        if _query_sum == 0:
            return np.zeros(len(gallery_histograms))

        _query_normalized = query_histogram / _query_sum

        _gallery_normalized = np.divide(
            gallery_histograms,
            _gallery_sums[:, np.newaxis],
            out=np.zeros_like(gallery_histograms, dtype=float),
            where=_gallery_sums[:, np.newaxis] > 0
        )

        # Histogram intersection: sum the minimum frequency of each visual word shared by the query and gallery image.
        _similarities = np.minimum(
            _query_normalized,
            _gallery_normalized
        ).sum(axis=1)

        return _similarities

    # 2. TF-IDF similarity (using cosine similarity).
    def tf_idf_similarity(query_histogram, gallery_histograms, idf):
        # Normalize the histograms to obtain term frequencies.
        _query_sum = query_histogram.sum()
        _gallery_sums = gallery_histograms.sum(axis=1)

        if _query_sum == 0:
            return np.zeros(len(gallery_histograms))

        _query_tf = query_histogram / _query_sum

        _gallery_tf = np.divide(
            gallery_histograms,
            _gallery_sums[:, np.newaxis],
            out=np.zeros_like(gallery_histograms, dtype=float),
            where=_gallery_sums[:, np.newaxis] > 0
        )

        # Multiply term frequencies by inverse document frequency.
        _query_tfidf = _query_tf * idf
        _gallery_tfidf = _gallery_tf * idf

        # Calculate cosine similarity between the query and gallery images.
        _query_norm = np.linalg.norm(_query_tfidf)
        _gallery_norms = np.linalg.norm(_gallery_tfidf, axis=1)

        _similarities = np.divide(
            _gallery_tfidf @ _query_tfidf,
            _gallery_norms * _query_norm,
            out=np.zeros(len(gallery_histograms)),
            where=(_gallery_norms * _query_norm) > 0
        )
        return _similarities

    # Ensuring that IDF weights were generated for every codebook size.
    for _k in K_VALUES:
        print(f"k={_k}: IDF weights shape: {idf_weights[_k].shape}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.1 Implementation of Similarity Measures

    Two similarity measures are implemented to compare the Bag-of-Visual-Words (BoW) histograms:
    1. Common Words (Histogram Intersection)
    2. TF-IDF Similarity (Cosine Similarity)

    The Common Words measure compares the normalized frequency of visual words shared between two images. Histogram intersection calculates the sum of the minimum frequency for each visual word, resulting in a similarity score between 0 and 1. This is a straightforward way of measuring how much visual information two images have in common.

    The TF-IDF measure gives greater importance to visual words that appear in fewer images, as these may be more useful for distinguishing between image categories. Term Frequency (TF) represents the normalized occurrence of each visual word within an image, while Inverse Document Frequency (IDF) reduces the importance of words appearing across many images. Cosine similarity is then used to compare the resulting TF-IDF vectors.

    Both measures use normalized histograms to reduce the influence of differences in the number of SIFT descriptors extracted from individual images. IDF weights are calculated using the training images only, avoiding the use of test-set information when determining word importance.

    The two measures were chosen to provide complementary approaches to image comparison: Histogram Intersection focuses on shared visual-word frequencies, while TF-IDF accounts for how distinctive each visual word is across the dataset.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Experiment 1: retrieving training images

    The queries are the training images. Report the mean reciprocal rank and how often, in percent, the correct category is in the top 3.
    """)
    return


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
    return


@app.cell
def _():
    # TODO
    return


if __name__ == "__main__":
    app.run()
