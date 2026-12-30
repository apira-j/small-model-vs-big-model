# Mistakes of the fine-tuned model

## test-0001

```
hello ! chez velmont on cherche un profil ingénieur ia (montreuil). côté rému : 33k€ par an. nous avons quitté oracle il y a deux ans. au quotidien : scikit-learn, databricks, sap, rest api. c'est un contrat à durée indéterminée. maîtrise professionnelle : anglais.
```

- Missed: contract=permanent
- Invented: none

## test-0007

```
Home > Jobs > Data Engineer  Kelvane  Save this job  entre 68K et 71k par an  contrat à durée indéterminée  remote  Votre profil  Spring Boot / R / Figma / C++  Levée de fonds de 12M€.  Share | Report
```

- Missed: contract=permanent
- Invented: contract=apprenticeship

## test-0011

```
Hello ! Chez Kelvane on cherche un profil ingénieur ia (remote). Prime de cooptation de 1000€. Au quotidien : Scala / Terraform. C'est un contrat à durée indéterminée.
```

- Missed: contract=permanent
- Invented: contract=apprenticeship, salary_max=1000.0, salary_min=1000.0, salary_period=day

## test-0014

```
Poste / Ingénieur DevOps

Réf : JOB-48213

Environnement technique -> CI/CD, R, MongoDB, Spring Boot, GCP

PS: contrat à durée indéterminée, dès 30 000€ brut annuel
```

- Missed: contract=permanent
- Invented: contract=fixed-term

## test-0021

```
Hello ! Chez Brumeo on cherche un profil consultant bi (Toulouse). Côté rému : 1500€ brut/mois. Levée de fonds de 12M€. Au quotidien : Databricks, Pandas, GCP, Angular, Rust. C'est un contrat en alternance (24 mois). Maîtrise professionnelle : français.
```

- Missed: skills=gcp
- Invented: skills=google cloud platform (gcp)

## test-0024

```
Poste / Développeur Full Stack

Nous avons quitté Oracle il y a deux ans.

Environnement technique -> Postgres / Elasticsearch / GCP / Snowflake

Maîtrise professionnelle : français

PS: contrat à durée indéterminée, entre 68K et 79k par an
```

- Missed: contract=permanent, skills=gcp
- Invented: contract=fixed-term, skills=google cloud platform (gcp)

## test-0025

```
Poste / Développeur Full Stack

Levée de fonds de 12M€.

Environnement technique -> Kafka + Pandas + R + Figma

Maîtrise professionnelle : italien et allemand

PS: contrat à durée indéterminée
```

- Missed: contract=permanent
- Invented: contract=apprenticeship

## test-0035

```
Hello ! Chez Lumetra on cherche un profil ingénieur ia (Lille). Côté rému : entre 33.000€ et 40K brut annuel. Nous avons quitté Oracle il y a deux ans. Au quotidien : Docker, Elasticsearch. C'est un contrat à durée indéterminée. Maîtrise professionnelle : italien.
```

- Missed: contract=permanent
- Invented: contract=fixed-term

## test-0046

```
Home > Jobs > Ingénieur IA  Arkiso  Save this job  entre 63K et 73k€ par an  contrat à durée indéterminée  Paris  Votre profil  Looker / Elasticsearch / Vue.js / Spark / Azure  Prime de cooptation de 1000€.  Share | Report
```

- Missed: contract=permanent
- Invented: none

## test-0047

```
Home > Jobs > Ingénieur IA  Lumetra  Save this job  dès 34 000€ brut annuel  contrat à durée indéterminée  remote  Votre profil  Scala, Spring Boot, Hugging Face, SAP, React  Niveau C1 en français  Prime de cooptation de 1000€.  Share | Report
```

- Missed: contract=permanent
- Invented: none

## test-0049

```
Poste / Développeur Backend

Navigo remboursé à 50%.

Environnement technique -> JavaScript, Looker, dbt, Scala, Git, AWS

Maîtrise professionnelle : italien

PS: stage conventionné
```

- Missed: none
- Invented: salary_max=50000.0, salary_period=day

## test-0051

```
Home > Jobs > Développeur Backend  Lumetra  Save this job  contrat à durée indéterminée  Bordeaux  Votre profil  Looker / Docker / Figma / GCP  Niveau C1 en espagnol  Levée de fonds de 12M€.  Share | Report
```

- Missed: contract=permanent
- Invented: contract=apprenticeship

## test-0052

```
Home > Jobs > ML Engineer  Orsia Group  Save this job  between 550€ and 650€ daily rate  freelance mission, 3 months  remote  What you bring  Elasticsearch + GCP + SQL + Spring Boot + Azure + Terraform  German and English is a must  We raised 12M€ last year.  Share | Report
```

- Missed: skills=gcp
- Invented: skills=google cloud platform (gcp)

## test-0055

```
Home > Jobs > Développeur Backend  Ferrano  Save this job  prestation en freelance  Nantes  Votre profil  Snowflake, Looker, GCP, Django, Tableau, MongoDB  Niveau C1 en français et anglais  Réf : JOB-48213  Share | Report
```

- Missed: skills=gcp
- Invented: skills=google cloud platform (gcp)

## test-0057

```
Home > Jobs > Ingénieur IA  Papillon Tech  Save this job  contrat à durée indéterminée  La Défense  Votre profil  Looker, Docker, React, MLflow, Node.js  Levée de fonds de 12M€.  Share | Report
```

- Missed: contract=permanent, skills=mlflow
- Invented: contract=apprenticeship, skills=machine learning flow

## test-0058

```
Poste / Développeur Backend

Navigo remboursé à 50%.

Environnement technique -> MLflow, Spring Boot, SQL, Snowflake

Niveau C1 en italien et français

PS: contrat à durée indéterminée, dès 61000€ par an
```

- Missed: contract=permanent
- Invented: contract=fixed-term

## hard-0000

```
We're Halden, a 12-person climate startup. Looking for someone who's happy writing Python all day and not scared of SQL. Knowing dbt would be a plus but we can teach you. Pay is 48 to 55k depending on experience, CDI, office near Gare de Lyon. The team speaks English, French is not needed.
```

- Missed: contract=permanent, skills=dbt
- Invented: none

## hard-0001

```
STAGE - 6 mois - Data Science (H/F)
Gratification : 1 400 € bruts mensuels + tickets restaurant (10,50 €)
Vous préparez un Bac+5. Python indispensable (pandas, scikit-learn). Des notions de deep learning avec PyTorch seraient appréciées.
Anglais lu et parlé.
```

- Missed: skills=pytorch
- Invented: skills=deep learning with pytorch

## hard-0002

```
Mission freelance, démarrage ASAP. TJM 550 max. Terraform, AWS, Kubernetes. 3 mois renouvelables, 100% remote. Merci d'envoyer CV + dispo.
```

- Missed: none
- Invented: salary_min=550.0

## hard-0006

```
AI Engineer Intern (6 months, April start)
You'll help us ship a RAG assistant for lawyers. We're looking for Python, LangChain and some experience with vector databases such as Qdrant. Docker is nice to have.
Stipend: €1,200–1,500/month. Our working language is English.
```

- Missed: skills=docker, skills=qdrant
- Invented: skills=vector databases like qdrant

## hard-0007

```
Data Analyst - secteur santé
CDI | Nantes | 38-42 K€ + prime annuelle de 2 000 €
Power BI (avancé), SQL, Excel.
Vous échangerez avec nos équipes de Madrid : l'espagnol est donc indispensable, l'anglais est un plus.
```

- Missed: languages=english, skills=power bi
- Invented: skills=power bi (advanced)

## hard-0009

```
Ingénieur MLOps (F/H), contrat à durée indéterminée. Rémunération : à partir de 52 000 € bruts annuels. Vous industrialisez nos modèles avec MLflow, Airflow et Docker sur GCP. Notre produit s'intègre avec Salesforce et SAP chez nos clients.
```

- Missed: contract=permanent, skills=gcp
- Invented: none

## hard-0011

```
Offre de stage : assistant·e marketing. Durée 4 mois. 4,50 €/heure. Suite Adobe non requise. Canva et Excel utilisés tous les jours. Italien courant car clientèle à Milan.
```

- Missed: none
- Invented: skills=adobe creative suite

## hard-0012

```
C++ / Qt developer for medical devices. Contractor, 6 months, 480 to 560 EUR per day, hybrid in Grenoble. Knowledge of Linux required. Rust? Not yet, maybe in 2028.
```

- Missed: skills=c++, skills=qt
- Invented: none

## hard-0013

```
Poste : Data Engineer
Société : Mirabeau Conseil
Expérience : 5 ans
Budget : 60K max
Type : CDI
Stack : Spark, Scala, Databricks, Azure
Langue : anglais professionnel (réunions avec Londres)
```

- Missed: salary_period=year
- Invented: salary_period=day

## hard-0015

```
URGENT !!! recherche admin sys linux + ansible + proxmox. salaire 2,8k/mois brut. cdi direct. pas de presta svp
```

- Missed: skills=linux
- Invented: skills=linux administration

## hard-0016

```
Apprenticeship – Software Tester
Work 3 weeks with us, 1 week at school. You will write automated tests in Python with Selenium and follow tickets in Jira. Pay from €1,050 per month depending on your age. French and English are both used in the team and required.
```

- Missed: skills=jira
- Invented: none

## hard-0017

```
Consultant SAP FI/CO. Déplacements fréquents en Allemagne, allemand courant obligatoire. Package : fixe 55-65k€, variable jusqu'à 10k€, voiture. CDI.
```

- Missed: skills=sap
- Invented: none

## hard-0018

```
Nous cherchons un·e développeur·se mobile. Kotlin pour Android, Swift pour iOS (l'un des deux suffit). Statut au choix du candidat, on en discute. Entre 400 et 450 € / jour.
```

- Missed: skills=kotlin, skills=swift
- Invented: skills=kotlin for android, skills=swift for ios

## hard-0019

```
Product Data Scientist @ Loopwell. A/B testing, SQL, R or Python. Up to €68k + equity. Paris 9e, permanent. We raised €20M in 2025. Fluent English needed, any other language is welcome.
```

- Missed: salary_period=year, skills=a/b testing
- Invented: salary_period=day

## hard-0022

```
Développeur Java confirmé
Java 17, Spring Boot, Hibernate, GitLab CI
Rennes, 2 jours de TT
Entre 42k et 50k selon profil, 13e mois inclus
CDI, démarrage janvier
Anglais technique
```

- Missed: salary_period=year, skills=java
- Invented: salary_period=month, skills=java 17

## hard-0023

```
Cloud security analyst. You'll review Azure configurations, write Sentinel queries in KQL and script in PowerShell. Two-year fixed-term contract. EUR 3,600 gross monthly. Dutch or French required, plus English.
```

- Missed: languages=english, skills=azure, skills=kql, skills=sentinel
- Invented: skills=kusto query language (kql)

## hard-0028

```
Ingénieur embarqué. Langage C, FreeRTOS, bus CAN. Une première expérience STM32 est un vrai plus. CDI à Toulouse. Salaire attractif.
```

- Missed: skills=stm32
- Invented: none
