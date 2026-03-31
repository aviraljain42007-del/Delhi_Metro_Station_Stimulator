# delhi metro path finder with machine learning

this is a python project that helps to find the fastest way between two stations in delhi metro.
it uses dijkstras algorithm for finding the route and also i added some machine learning models to predic travel time, crowds and dealy.

## features
- smart routing. it reads from dataset csv to build the graph.
- added ai predictions using scikit learn. 
- automaticly handles changing metro lines and adds 5 mins wait time.
- numbered menu so you dont have to type full station name correctly.
- predicts if there will be delay and how crowded station is.

## lines covered
- blue line
- blue branch
- magenta line

## how to use
you need python 3 installed.
first insall the required libs:
`pip install pandas numpy scikit-learn`

then run the program:
`python metro_simulator.py`

it will ask you to select source and destnation from a list. then it prints the path and the ml based prediction at the end.

## how the ml works
i generated a synthetic dataset of 5000 rides having diferent peaks, weekends and hub stations.
then i used:
1. random forest regressor for predcting travel time (because it depends on line, time, stations)
2. random forest classifier to predict crowd at the stations (low, medium, high)
3. decision tree for delay prediction (minor or modrate delay based on crowd and peak hours)

## tech used
- python
- pandas & numpy
- scikit learn
- graphs & dijkstras algorithm

Name - Aviral Jain
registration no. 25BCE10216
