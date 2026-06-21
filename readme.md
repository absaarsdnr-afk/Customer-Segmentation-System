# Customer Segmentation System

## Overview

This project performs customer segmentation using unsupervised machine learning techniques on mall customer data.

The goal is to identify distinct customer groups based on Annual Income and Spending Score.

## Algorithms Used

* K-Means Clustering
* Hierarchical Clustering
* DBSCAN

## Technologies

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* SciPy

## Methodology

1. Load customer dataset
2. Select Annual Income and Spending Score
3. Apply K-Means clustering
4. Apply Hierarchical clustering
5. Apply DBSCAN clustering
6. Compare clustering performance using Silhouette Score

## Results

* K-Means identified 5 major customer groups.
* Hierarchical clustering produced similar segmentation.
* DBSCAN identified density-based clusters and noise points.
* Silhouette Score was used for performance comparison.

## Dataset

Mall Customers Dataset

Features:

* Customer ID
* Gender
* Age
* Annual Income
* Spending Score
