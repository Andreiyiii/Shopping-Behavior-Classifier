import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Load shopping data from a CSV file `filename` and convert into a list of
    evidence lists and a list of labels. Return a tuple (evidence, labels).
    """

    with open(filename) as f:
        reader=csv.reader(f)
        next(reader)
        # for text in reader:
        #     print(text)

        months = {
        "Jan": 0, "Feb": 1, "Mar": 2, "Apr": 3, "May": 4, "June": 5,
        "Jul": 6, "Aug": 7, "Sep": 8, "Oct": 9, "Nov": 10, "Dec": 11
    }

        evidence=[]
        labels=[]
        for row in reader:
            evidence_row=[]
            evidence_row = [
                int(row[0]),                       
                float(row[1]),                     
                int(row[2]),                       
                float(row[3]),                    
                int(row[4]),                       
                float(row[5]),                     
                float(row[6]),                     
                float(row[7]),                     
                float(row[8]),                     
                float(row[9]),                     
                months[row[10]],                   
                int(row[11]),                      
                int(row[12]),                      
                int(row[13]),                      
                int(row[14]),
                ]
            if row[15]=="Returning_Visitor":
                evidence_row.append(1)
            else:
                evidence_row.append(0)          

            if row[16]=="TRUE":
                evidence_row.append(1)
            else:
                evidence_row.append(0)        
            

            if row[17]=="TRUE":
                labels.append(1)
            else:
                labels.append(0)
            evidence.append(evidence_row)

    return (evidence,labels)




def train_model(evidence, labels):

    model=KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence,labels)
    return model




def evaluate(labels, predictions):
    """

    `sensitivity` represents the "true positive rate": the proportion of
    actual positive labels that were accurately identified.

    `specificity`represents the "true negative rate": the proportion of
    actual negative labels that were accurately identified.
    """
    
    labels_pos=0
    labels_neg=0
    true_pos=0
    true_neg=0

    
    for index in range(len(labels)):
        if labels[index]==1:
            labels_pos+=1
            if predictions[index]==1:
                true_pos+=1
        else:
            labels_neg+=1
            if predictions[index]==0:
                true_neg+=1


    sensitivity=true_pos/labels_pos if labels_pos!=0 else 0 
    specificity=true_neg/labels_neg if labels_neg!=0 else 0
    return (sensitivity,specificity)

if __name__ == "__main__":
    main()
