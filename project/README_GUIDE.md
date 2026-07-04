# Beginner-Friendly Guide

This project is a simple biometric scanner demo. It shows how a system can use
face and fingerprint data to decide whether a person is who they claim to be.

Think of it like this:
- a face image is taken,
- a fingerprint image is taken,
- the system compares them with saved examples,
- it gives a score showing how similar they are,
- then it decides whether to accept or reject.

The goal is not to build a production-grade security system. The goal is to
show the full workflow in a clear and educational way.

---

## What this project is trying to do

This project is split into a few simple parts:

1. Data preparation
   - Organizes images into training and testing folders.
   - This is the step where the system gets ready to learn from examples.

2. Preprocessing
   - Cleans and improves the images so they are easier to compare.
   - This helps reduce noise and makes the data more consistent.

3. Feature extraction
   - Converts each image into a compact set of values called a template.
   - A template is like a fingerprint signature of the image.

4. Matching
   - Compares the new template to saved templates.
   - It returns a similarity score.

5. Evaluation
   - Measures how well the system performs.
   - It creates charts and calculates error rates.

6. Fusion
   - Combines face and fingerprint results into one final decision.

7. Security
   - Protects the saved templates with encryption and permission settings.

---

## What each main file does

### backend/pipeline.py
This is the main runner. It starts the full process from beginning to end.
It runs the steps for both face and fingerprint data and produces results.

### backend/data_prep.py
This prepares the dataset by splitting images into enrolment and test groups.
Enrolment images are used to build known examples. Test images are used to
check whether the system can recognize them correctly.

### backend/preprocessing.py
This improves the images before they are compared. It helps the system focus
on the important parts of the image instead of noise.

### backend/feature_extraction.py
This turns each image into a compact representation. These representations are
saved and later compared.

### backend/matching.py
This compares one new image against the stored ones. It produces a matching
score and supports verification and identification.

### backend/evaluation.py
This tests the system's accuracy. It creates charts and calculates how often
it accepts the wrong person or rejects the right person.

### backend/fusion.py
This combines the face and fingerprint results. The goal is to make the final
decision stronger and more reliable.

### backend/security.py
This adds privacy protections. It locks file permissions, encrypts templates,
and adds a simple reversible-style transformation for extra protection.

### backend/api.py
This turns the project into a live service. Instead of running everything in one
script, you can send images to it through a web API.

---

## How the project works step by step

### Step 1: Prepare the images
The system expects image folders for each subject.
Example structure:
- data/face/raw/s1/...
- data/fingerprint/raw/s1/...

### Step 2: Run the pipeline
When you run the pipeline, it will:
- split the images into enrolment and test sets,
- clean the images,
- create templates,
- compare them,
- generate charts,
- save the results.

### Step 3: Use the API
After the pipeline has run once, the API can use the saved templates to:
- enroll a new person,
- verify a claimed identity,
- identify the best match.

---

## How to run it

### Install dependencies
Run:

```bash
py -3 -m pip install -r requirements.txt
```

### Run the full pipeline
Run:

```bash
py -3 -m backend.pipeline
```

### Start the API server
Run:

```bash
py -3 -m uvicorn backend.api:app --reload --port 8000
```

Then open:
- http://127.0.0.1:8000/docs

---

## What you should expect

When you run the project, you should see:
- printed progress messages,
- charts saved in the outputs folder,
- saved templates in the templates folder.

These files help you understand the system's behavior.

---

## Important note for beginners

The current data is dummy sample data. That means it is useful for testing the
system and for learning the workflow, but it is not realistic biometric data.
So the results are not meant to be perfect or professional-grade.

The project is designed as a teaching and lab project first.

---

## In one sentence

This project is a beginner-friendly demo of a biometric recognition system that
uses face and fingerprint data to compare, evaluate, and protect identity data.
