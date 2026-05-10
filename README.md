Student Pass / Fail Prediction
KNN vs MLP – Machine Learning Classification Project
Përshkrimi i Projektit

Ky projekt ka për qëllim krahasimin e performancës së dy algoritmeve të Inteligjencës Artificiale, K-Nearest Neighbors (KNN) dhe Multiple Layer Perceptron (MLP), në një problem real të klasifikimit binar. Problemi trajton parashikimin nëse një student kalon (Pass) apo dështon (Fail) provimin final, bazuar në faktorë akademikë, socialë dhe personalë.

Projekti është realizuar në kuadër të Detyrës Semestrale – Inteligjencë Artificiale dhe përdor një dataset real të marrë nga një burim publik.

Dataset

Emri: Student Performance Factors

Burimi: Kaggle

Lloji i problemit: Binary Classification

Target Variable: Pass_Fail

1 → Exam_Score ≥ 70

0 → Exam_Score < 70

Dataset-i përmban:

të dhëna numerike (Hours_Studied, Attendance, Sleep_Hours, etj.)

të dhëna kategorike (Parental_Involvement, School_Type, Gender, etj.)

Algoritmet e Përdorura
1. K-Nearest Neighbors (KNN)

Algoritëm i thjeshtë i bazuar në distancë

I ndjeshëm ndaj scaling-ut të të dhënave

Përdoret si model bazë për krahasim

2. Multiple Layer Perceptron (MLP)

Rrjet neural artificial

I aftë të mësojë marrëdhënie jo-lineare

Më i përshtatshëm për probleme komplekse reale

Preprocessing i të Dhënave

Pastrimi i të dhënave

Ndarja e tipareve numerike dhe kategorike

StandardScaler për normalizimin e të dhënave numerike

One-Hot Encoding për variablat kategorike

Përdorimi i Pipeline dhe ColumnTransformer për shmangie të data leakage

Metodologjia e Vlerësimit

Të dhënat janë ndarë në:

Train set: 80%

Test set: 20% (me stratify)

Metrikat e përdorura:

Accuracy

F1-score

Confusion Matrix

Rezultatet

Rezultatet tregojnë se:

Të dy algoritmet performojnë mirë në parashikimin e suksesit akademik

MLP arrin vlera më të larta të Accuracy dhe F1-score

MLP ka më pak gabime klasifikimi krahasuar me KNN

Konkluzioni

Nga analiza krahasuese përfundohet se:

KNN është i thjeshtë dhe i lehtë për implementim

MLP ofron performancë më të mirë për dataset-e komplekse

Zgjedhja e algoritmit ka ndikim të drejtpërdrejtë në cilësinë e parashikimit

Ky projekt demonstron përdorimin praktik të Machine Learning në një problem real të jetës së përditshme, konkretisht në fushën e arsimit.

Teknologjitë e Përdorura

Python

Pandas, NumPy

Scikit-learn

Matplotlib, Seaborn

Autori

Dhurim Zogaj
Student – UBT
Lënda: Inteligjencë Artificiale
Profesor: Ylli Rexhaj

Referenca

[1] T. M. Mitchell, Machine Learning, McGraw-Hill, 1997.
[2] I. Goodfellow, Y. Bengio, A. Courville, Deep Learning, MIT Press, 2016.
[3] S. Raschka, Python Machine Learning, Packt Publishing, 2019.
[4] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” JMLR, 2011.
[5] Kaggle, “Student Performance Factors Dataset,” 2025.