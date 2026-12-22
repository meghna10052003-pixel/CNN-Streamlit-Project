"""
CNN Image Classification and Streamlit Application
Student : Meghna
Batch   : November 2026-27
Dataset : MNIST (handwritten digits 0 to 9)
App     : Student Marks Calculator (Streamlit)

How to run
----------
Part A (CNN)      : python Meghna_CNN_Streamlit_Project.py
Part B (Streamlit): streamlit run Meghna_CNN_Streamlit_Project.py

Libraries needed: tensorflow, numpy, matplotlib, streamlit, pandas
Part A saves its charts as PNG files in a folder called report_images
(these are only used for the PDF report, they are not part of the submission).
"""

import os

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
OUTPUT_DIR = "report_images"   # folder where Part A saves its charts
SHOW_PLOTS = False             # set to True if you also want chart windows
EPOCHS = 5
BATCH_SIZE = 128
CLASS_NAMES = [str(i) for i in range(10)]   # digits 0 to 9


def save_figure(fig, file_name):
    """Save a matplotlib figure inside OUTPUT_DIR and close it."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, file_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved chart: {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# ===========================================================================
# PART A - CNN IMAGE CLASSIFICATION (MNIST)
# ===========================================================================
def part_a_cnn():
    # TensorFlow is imported here so that Part B (Streamlit) starts quickly.
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    np.random.seed(42)
    tf.random.set_seed(42)

    # ---- Step 1: Load the data and understand it ---------------------------
    print("\n=== Step 1: Dataset ===")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print("Training images:", x_train.shape)
    print("Test images    :", x_test.shape)
    print("Image shape    :", x_train.shape[1:], "(28 x 28, grayscale)")
    print("Classes        :", CLASS_NAMES)
    print("Pixel range    :", x_train.min(), "to", x_train.max())
    print("Images per class (train):", np.bincount(y_train).tolist())

    # Sample images with their labels
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.6))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(x_train[i], cmap="gray")
        ax.set_title(f"Label: {y_train[i]}")
        ax.axis("off")
    fig.suptitle("Sample MNIST training images")
    save_figure(fig, "01_sample_images.png")

    # ---- Step 2: Preprocess images and labels ------------------------------
    print("\n=== Step 2: Preprocessing ===")
    # Scale pixels from 0-255 to 0-1 and add a channel dimension (28, 28, 1)
    x_train_p = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test_p = (x_test.astype("float32") / 255.0)[..., np.newaxis]
    # One-hot encode labels, for example 3 -> [0,0,0,1,0,0,0,0,0,0]
    y_train_p = keras.utils.to_categorical(y_train, 10)
    y_test_p = keras.utils.to_categorical(y_test, 10)
    print("New image shape:", x_train_p.shape)
    print("New label shape:", y_train_p.shape)

    # ---- Step 3: Build and train the CNN -----------------------------------
    print("\n=== Step 3: CNN model ===")
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Conv2D(64, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Flatten(),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Print the model summary and also save it as an image for the report
    summary_lines = []
    model.summary(print_fn=summary_lines.append)
    print("\n".join(summary_lines))
    fig = plt.figure(figsize=(9, 5))
    fig.text(0.01, 0.99, "\n".join(summary_lines), family="monospace",
             fontsize=8, va="top")
    save_figure(fig, "02_model_summary.png")

    history = model.fit(
        x_train_p,
        y_train_p,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,   # 10% of training data is used for validation
        verbose=2,
    )

    # ---- Step 4: Training and validation curves ----------------------------
    epochs_range = range(1, EPOCHS + 1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, history.history["accuracy"], marker="o", label="Training")
    ax.plot(epochs_range, history.history["val_accuracy"], marker="o", label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training and validation accuracy")
    ax.set_xticks(list(epochs_range))
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "03_accuracy_curve.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs_range, history.history["loss"], marker="o", label="Training")
    ax.plot(epochs_range, history.history["val_loss"], marker="o", label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation loss")
    ax.set_xticks(list(epochs_range))
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "04_loss_curve.png")

    # ---- Step 5: Evaluate on the test data ---------------------------------
    print("\n=== Step 5: Test performance ===")
    test_loss, test_acc = model.evaluate(x_test_p, y_test_p, verbose=0)
    print(f"Test loss    : {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    probabilities = model.predict(x_test_p, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    correct_mask = predicted == y_test
    print(f"Correct predictions  : {int(correct_mask.sum())} out of {len(y_test)}")
    print(f"Incorrect predictions: {int((~correct_mask).sum())} out of {len(y_test)}")

    # ---- Step 6: Actual vs predicted labels --------------------------------
    def show_predictions(indexes, title, file_name):
        fig, axes = plt.subplots(2, 5, figsize=(9, 4.4))
        for ax, idx in zip(axes.ravel(), indexes):
            ax.imshow(x_test[idx], cmap="gray")
            is_right = predicted[idx] == y_test[idx]
            ax.set_title(f"Actual: {y_test[idx]}  Pred: {predicted[idx]}",
                         color="green" if is_right else "red", fontsize=9)
            ax.axis("off")
        fig.suptitle(title)
        save_figure(fig, file_name)

    show_predictions(range(10), "First 10 test images: actual vs predicted",
                     "05_sample_predictions.png")
    wrong_indexes = np.where(~correct_mask)[0][:10]
    show_predictions(wrong_indexes, "Incorrect predictions (actual vs predicted)",
                     "06_incorrect_predictions.png")

    # Which digits does the model confuse most often?
    confusion = {}
    for idx in np.where(~correct_mask)[0]:
        pair = (int(y_test[idx]), int(predicted[idx]))
        confusion[pair] = confusion.get(pair, 0) + 1
    print("\nMost common mistakes (actual -> predicted : count):")
    for (actual, pred), count in sorted(confusion.items(), key=lambda p: -p[1])[:5]:
        print(f"  {actual} -> {pred} : {count}")

    print("\nPart A finished. Charts are saved in the folder:", OUTPUT_DIR)


# ===========================================================================
# PART B - STREAMLIT APPLICATION (Student Marks Calculator)
# ===========================================================================
def get_grade(percentage):
    """Return a grade letter for a percentage."""
    if percentage >= 90:
        return "A+"
    if percentage >= 80:
        return "A"
    if percentage >= 70:
        return "B"
    if percentage >= 60:
        return "C"
    if percentage >= 50:
        return "D"
    if percentage >= 33:
        return "E"
    return "F"


def part_b_streamlit():
    import pandas as pd
    import streamlit as st

    PASS_PERCENT = 33   # a student must score at least 33% in every subject

    st.set_page_config(page_title="Student Marks Calculator", page_icon="🎓")
    st.title("🎓 Student Marks Calculator")
    st.write(
        "Enter the student's name and the marks for each subject. "
        "The app calculates the total, percentage, grade and pass/fail result."
    )
    st.caption(f"Instructions: marks cannot be negative or more than the maximum "
               f"marks. A student passes if every subject is at least {PASS_PERCENT}%.")

    # ---- Inputs -------------------------------------------------------------
    student_name = st.text_input("Student name")
    col_a, col_b = st.columns(2)
    num_subjects = col_a.slider("Number of subjects", min_value=2, max_value=8, value=5)
    max_marks = col_b.number_input("Maximum marks per subject", min_value=1.0,
                                   value=100.0, step=1.0)

    st.subheader("Subjects and marks")
    default_names = ["Maths", "Science", "English", "Hindi", "Computer",
                     "History", "Geography", "Art"]
    subject_names = []
    subject_marks = []
    for i in range(num_subjects):
        c1, c2 = st.columns([2, 1])
        subject_names.append(c1.text_input(f"Subject {i + 1} name",
                                           value=default_names[i], key=f"name_{i}"))
        subject_marks.append(c2.number_input("Marks", min_value=0.0, value=0.0,
                                             step=1.0, key=f"marks_{i}"))

    # ---- Processing and output ---------------------------------------------
    if st.button("Calculate result"):
        # Basic invalid-input handling
        clean_names = [name.strip() for name in subject_names]
        errors = []
        if not student_name.strip():
            errors.append("Please enter the student's name.")
        if any(name == "" for name in clean_names):
            errors.append("Every subject needs a name.")
        elif len(set(n.lower() for n in clean_names)) != len(clean_names):
            errors.append("Subject names must be different from each other.")
        for name, marks in zip(clean_names, subject_marks):
            if marks > max_marks:
                errors.append(f"Marks for {name or 'a subject'} ({marks:g}) are "
                              f"more than the maximum marks ({max_marks:g}).")

        if errors:
            for message in errors:
                st.error(message)
        else:
            total = sum(subject_marks)
            out_of = max_marks * num_subjects
            percentage = total / out_of * 100
            grade = get_grade(percentage)
            failed = [n for n, m in zip(clean_names, subject_marks)
                      if m / max_marks * 100 < PASS_PERCENT]

            st.success(f"Result calculated for {student_name.strip()}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Total marks", f"{total:g} / {out_of:g}")
            m2.metric("Percentage", f"{percentage:.2f}%")
            m3.metric("Grade", grade)

            if failed:
                st.error("Result: FAIL (below the pass mark in: " + ", ".join(failed) + ")")
            else:
                st.success("Result: PASS")

            table = pd.DataFrame({
                "Subject": clean_names,
                "Marks": subject_marks,
                "Percentage": [round(m / max_marks * 100, 1) for m in subject_marks],
            })
            st.dataframe(table, hide_index=True)
            st.bar_chart(table.set_index("Subject")["Marks"])

            best = table.loc[table["Marks"].idxmax(), "Subject"]
            weakest = table.loc[table["Marks"].idxmin(), "Subject"]
            st.info(f"Best subject: {best}  |  Needs most improvement: {weakest}")


# ===========================================================================
# Start point: Streamlit runs Part B, plain Python runs Part A
# ===========================================================================
def running_inside_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


if running_inside_streamlit():
    part_b_streamlit()
elif __name__ == "__main__":
    part_a_cnn()
