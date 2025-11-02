# Naive Bayes

## Implementation
The datasets are loaded in from their CSV files as a list of tuples, where each 
tuple contains in the first element the text as a list of tokenized strings, and 
in the second element the label.  A vocabulary is constructed by running through 
the training sentences and adding each word to a Python set, which keeps track of 
duplicates for us, then returns the vocabulary as a list of strings.  From there, 
using the generated vocabulary and the tuple list from the training set, a 
dataframe is constructed where the rows represent sentences, the columns are 
every word in the vocabulary and the 'LABEL' column, and each cell is the number 
of times the word appears in that sentence.  

Training for the classifier involves grabbing all the unique labels for the training set, and then for 
each label, calculating the probability of getting that label in the whole 
document (the prior) by getting the log of the number of class appearances by 
the number of total sentences. Then for each word, we get the log of dividing 
the number of times the word appears in the class by the number of total words 
in the class for the likelihood.  If smoothing is enabled, each count of a word 
is bumped up by 1 and the total word counts are bumped up by the cardinality of 
the full vocabulary.  Dictionaries of the priors and likelihoods are returned 
for use in the classifier.  The classifier takes a sentence, runs through each 
word, calculates the probability for each word for each label and keeps a 
running total of the probabilities.  If a word hasn't been seen, it simply uses 
the probability of the label currently being checked against.  The label with 
the highest probability for that sentence is returned.

This code can be extended to other labelled text-based datasets; so long as they are
in CSVs with a column called 'Text' for the full sentence text and 'Label' for the label, simply use `read_csv_to_tuple`
as I do here and use the construction, training and classification methods the same way as I do for these two datasets.

## Confusion Matrices
Methods for building confusion matrices and their associated stats for recall, precision
and accuracy are included.  Confusion matrices output dataframes with whole-number
counts and the metrics method takes those matrices and outputs the stats as a dictionary with the labels
as keys (as well as 'macroaverage_accuracy' as a key for that stat).

## About the Datasets
The review dataset can be found [here](https://www.cs.cornell.edu/people/pabo/movie-review-data/) 
and the newsgroup dataset can be found [here](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups).
Both are included in this repo.