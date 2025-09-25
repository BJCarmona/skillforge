"""
This file contains the course data for the StudyEnvironment class.
"""
import numpy as np

# Columns: [Difficulty (D), Weight (W), Additional Info..., Course Name]
COURSE_DATA = [
    [0.8, 5, "Programming with variables 1/1"],
    [0.8, 5, "How LLMs Work 1/1"],
    [0.8, 2, "How Technology Works 1/1"],
    [0.8, 2, "Search Engines 1/2"],
    [0.8, 2, "Search Engines 2/2"],
    [0.8, 3, "Cryptocurrency 1/2"],
    [0.8, 3, "Cryptocurrency 2/2"],
    [0.8, 4, "Event-Driven Programming 1/1"],
    [0.8, 3, "Quantum Computing 1/3"],
    [0.8, 3, "Quantum Computing 2/3"],
    [0.8, 3, "Quantum Computing 3/3"],
    [0.8, 2, "Thinking In Code 1/1"],
    [0.8, 5, "Computer Science Fundamentals 1/2"],
    [0.8, 5, "Computer Science Fundamentals 2/2"],
    [0.8, 4, "Programming with Python 1/2"],
    [0.8, 4, "Programming with Python 2/2"],
    [0.8, 5, "Introduction to Neural Networks 1/2"],
    [0.8, 5, "Introduction to Neural Networks 2/2"],
    [0.8, 3, "Exploring Data Visually 1/1"],
    [0.8, 4, "Predicting with Probability 1/1"],
    [0.8, 4, "Regression and Classification 1/2"],
    [0.8, 4, "Regression and Classification 2/2"],
    [0.8, 5, "Introduction to Probability 1/1"],
    [0.8, 2, "Everyday Math 1/1"],
    [0.8, 2, "Mathematical Thinking 1/1"],
    [0.8, 3, "Number Theory 1/3"],
    [0.8, 3, "Number Theory 2/3"],
    [0.8, 3, "Number Theory 3/3"],
    [0.8, 1, "Infinity 1/1"],
    [0.8, 1, "Math History 1/1"],
    [0.8, 3, "Geometric Thinking 1/3"],
    [0.8, 3, "Geometric Thinking 2/3"],
    [0.8, 3, "Geometric Thinking 3/3"],
    [0.8, 4, "Logic 1/1"],
    [0.8, 4, "Logic II 1/2"],
    [0.8, 4, "Logic II 2/2"],
    [0.8, 3, "Group Theory 1/2"],
    [0.8, 3, "Group Theory 2/2"],
    [0.8, 2, "Solving Equations 1/1"],
    [0.8, 4, "Functions 1/2"],
    [0.8, 4, "Functions 2/2"],
    [0.8, 3, "Geometry 1/2"],
    [0.8, 3, "Geometry 2/2"],
    [0.8, 5, "Linear Algebra 1/4"],
    [0.8, 5, "Linear Algebra 2/4"],
    [0.8, 5, "Linear Algebra 3/4"],
    [0.8, 5, "Linear Algebra 4/4"],
    [0.8, 5, "Calculus 1/3"],
    [0.8, 5, "Calculus 2/3"],
    [0.8, 5, "Calculus 3/3"],
    [0.8, 4, "Bayesian Probability 1/2"],
    [0.8, 4, "Bayesian Probability 2/2"],
    [0.8, 4, "Classical Mechanics 1/3"],
    [0.8, 4, "Classical Mechanics 2/3"],
    [0.8, 4, "Classical Mechanics 3/3"],
    [0.8, 5, "Electricity and Magnetism 1/1"],
    [0.8, 2, "Scientific Thinking 1/3"],
    [0.8, 2, "Scientific Thinking 2/3"],
    [0.8, 2, "Scientific Thinking 3/3"],
    [0.8, 1, "Physics of the Everyday 1/2"],
    [0.8, 1, "Physics of the Everyday 2/2"],
    [0.8, 3, "Quantum Mechanics with Sabine 1/1"],
    [0.8, 3, "Special Relativity 1/2"],
    [0.8, 3, "Special Relativity 2/2"],
    [0.8, 1, "Kurzgesagt - Beyond the Nutshell 1/1"],
    [0.8, 2, "Casino Probability 1/1"],
    [0.8, 2, "Real-World Algebra 1/1"],
    [0.8, 1, "Visual Algebra 1/1"],
]

# Define column indices for clarity
DIFFICULTY_INDEX = 0
WEIGHT_INDEX = 1
NAME_INDEX = 2  # Last column is the course name

# Convert to structured arrays for easy access
COURSE_MATRIX = np.array([row[:-1] for row in COURSE_DATA], dtype=np.float32)  # Exclude names
COURSE_NAMES = [row[NAME_INDEX] for row in COURSE_DATA]  # Extract course names separately

# Normalize weights (column index 1)
COURSE_MATRIX[:, 1] /= np.sum(COURSE_MATRIX[:, 1])  # Ensures sum of weights = 1
