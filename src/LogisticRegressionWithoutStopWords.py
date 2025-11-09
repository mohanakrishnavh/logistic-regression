#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Logistic Regression spam classifier with stop words filtering.

This module implements a logistic regression classifier to distinguish between
spam and ham (non-spam) emails. It trains on labeled data and evaluates
performance on test data, using stop words filtering to improve accuracy.
"""

import os
import re
import sys

import numpy as np


# Learning rate for gradient descent
ETA = 0.001
# Regularization parameter
LAMBDA = 3

# Global data structures
file_data = []
weight_vector = {}


def sigmoid(x):
    """Calculate the sigmoid function.
    
    Args:
        x: Input value (float or numpy array)
        
    Returns:
        float: Sigmoid of x, bounded between 0 and 1
    """
    return 1 / (1 + np.exp(-x))



def get_all_words(path, stop_words_path=None):
    """Extract and process words from ham and spam email files.
    
    Reads all email files from the training directory, tokenizes them,
    and stores token frequency information for each file.
    
    Args:
        path: Path to the training data directory containing 'ham' and 'spam' subdirectories
        stop_words_path: Optional path to file containing stop words to filter out
    """
    ham_path = path + '/ham'
    spam_path = path + '/spam'
    ham_directory = os.listdir(ham_path)
    spam_directory = os.listdir(spam_path)
    
    stop_words = []
    if stop_words_path is not None:
        with open(stop_words_path, 'r', encoding='iso-8859-1') as f:
            regex = re.compile(r'\W*')
            stop_words = regex.split(f.read())
    
    # Process ham (non-spam) emails
    for file in ham_directory:
        ham_file_path = ham_path + '/' + file
        with open(ham_file_path, 'r', encoding='iso-8859-1') as f:
            read_section = f.read()
        
        # Tokenize and filter
        ham_tokens = re.split(r'\W*', read_section)
        ham_tokens_list = [
            single_token.lower() 
            for single_token in ham_tokens 
            if len(single_token) > 1 and single_token not in stop_words
        ]
        
        # Count token frequencies
        store = {}
        for token in ham_tokens_list:
            if token in store:
                store[token] += 1.0
            else:
                store[token] = 1.0
            
            if token not in weight_vector:
                weight_vector[token] = 0
        
        file_data.append({
            'fileName': file,
            'text': read_section,
            'fileTokens': store,
            'class': 1  # Ham class
        })
    
    # Process spam emails
    for file in spam_directory:
        spam_file_path = spam_path + '/' + file
        with open(spam_file_path, 'r', encoding='iso-8859-1') as f:
            read_section = f.read()
        
        # Tokenize and filter
        spam_tokens = re.split(r'\W*', read_section)
        spam_tokens_list = [
            single_token.lower() 
            for single_token in spam_tokens 
            if len(single_token) > 1 and single_token not in stop_words
        ]
        
        # Count token frequencies
        store = {}
        for token in spam_tokens_list:
            if token in store:
                store[token] += 1.0
            else:
                store[token] = 1.0
            
            if token not in weight_vector:
                weight_vector[token] = 0
        
        file_data.append({
            'fileName': file,
            'text': read_section,
            'fileTokens': store,
            'class': 0  # Spam class
        })



def gradient_descent():
    """Perform gradient descent optimization for 100 iterations.
    
    Iteratively updates weights to minimize classification error using
    gradient descent with L2 regularization.
    """
    for i in range(1, 100):
        update_error()
        update_weights()


def update_error():
    """Calculate and update prediction error for all training files.
    
    Computes the sigmoid of weighted token sums for each file and
    stores the prediction in the file's error field.
    
    Returns:
        float: Total error across all training files
    """
    error = 0
    for every_file in file_data:
        keys = every_file["fileTokens"]
        sum_value = 1
        for token in keys:
            sum_value += keys[token] * weight_vector[token]
        every_file["error"] = sigmoid(sum_value)
        error += every_file["error"]
    print(error)
    return error


def update_weights():
    """Update weight vector using gradient descent with L2 regularization.
    
    Adjusts each token's weight based on prediction errors across all files,
    applying learning rate (ETA) and L2 regularization (LAMBDA).
    """
    keys = weight_vector.keys()
    for token in keys:
        sum_value = 0
        for every_file in file_data:
            tokens = every_file["fileTokens"]
            true_value = every_file["class"]
            if token in tokens:
                sum_value += tokens[token] * (true_value - every_file["error"])
        
        weight_vector[token] += (sum_value * ETA) - (ETA * LAMBDA * weight_vector[token])



def test(path):
    """Test the trained classifier on test data.
    
    Evaluates the trained model on test emails and counts correct and
    incorrect classifications for both ham and spam categories.
    
    Args:
        path: Path to test data directory containing 'ham' and 'spam' subdirectories
        
    Returns:
        tuple: (ham_correct, ham_wrong, spam_correct, spam_wrong) counts
    """
    ham_path = path + '/ham'
    spam_path = path + '/spam'
    ham_directory = os.listdir(ham_path)
    spam_directory = os.listdir(spam_path)
    
    ham_correct = 0
    spam_correct = 0
    ham_wrong = 0
    spam_wrong = 0
    
    # Test ham emails
    for every_file in ham_directory:
        ham_file_path = ham_path + '/' + every_file
        with open(ham_file_path, 'r', encoding='iso-8859-1') as f:
            read_section = f.read()
        
        ham_tokens = re.split(r'\W*', read_section)
        ham_tokens_list = [
            single_token.lower() 
            for single_token in ham_tokens 
            if len(single_token) > 1
        ]
        
        sum_value = 0
        store = {}
        for token in ham_tokens_list:
            if token in store:
                store[token] += 1.0
            else:
                store[token] = 1.0
        
        for token in ham_tokens_list:
            if token in weight_vector:
                sum_value += weight_vector[token] * store[token]
        
        sum_value = sigmoid(sum_value)
        if sum_value > 0.5:
            ham_correct += 1
        else:
            ham_wrong += 1
    
    # Test spam emails
    for file in spam_directory:
        spam_file_path = spam_path + '/' + file
        with open(spam_file_path, 'r', encoding='iso-8859-1') as f:
            read_section = f.read()
        
        spam_tokens = re.split(r'\W*', read_section)
        spam_tokens_list = [
            single_token.lower() 
            for single_token in spam_tokens 
            if len(single_token) > 1
        ]
        
        sum_value = 0
        store = {}
        for token in spam_tokens_list:
            if token in store:
                store[token] += 1.0
            else:
                store[token] = 1.0
        
        for token in spam_tokens_list:
            if token in weight_vector:
                sum_value += weight_vector[token] * store[token]
        
        sum_value = sigmoid(sum_value)
        if sum_value <= 0.5:
            spam_correct += 1
        else:
            spam_wrong += 1
    
    return ham_correct, ham_wrong, spam_correct, spam_wrong



def main():
    """Main function to run the logistic regression spam classifier.
    
    Validates command-line arguments, loads training data, trains the model,
    and evaluates performance on test data.
    """
    if len(sys.argv) != 3:
        print("Incorrect Arguments! Please specify input as: "
              "python LogisticRegression.py <train-data-path> <test-data-path>")
        sys.exit(1)
    
    train_data = sys.argv[1]
    test_data = sys.argv[2]
    
    # Get the directory of the script and construct path to stopwords file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    stop_words_path = os.path.join(script_dir, '..', 'data', 'stopwords.txt')
    
    # Train the model
    get_all_words(train_data, stop_words_path)
    gradient_descent()
    
    # Test the model
    result = test(test_data)
    
    # Display results
    print("Logistic Regression with stop words:")
    print(f"Number of ham files classified successfully: {result[0]}")
    print(f"Ham files not classified successfully: {result[1]}")
    print(f"Number of spam files classified successfully: {result[2]}")
    print(f"Spam files not classified successfully: {result[3]}")
    
    # Calculate and display accuracy
    total_correct = result[0] + result[2]
    total_files = result[0] + result[1] + result[2] + result[3]
    accuracy = (100 * total_correct / float(total_files))
    print(f"Accuracy: {accuracy}")
    print("\n")


if __name__ == "__main__":
    main()