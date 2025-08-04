import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
def load_and_preprocess():
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    # Load and clean
    df = pd.read_csv("data/cicids2017_cleaned.csv", low_memory=False)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df['Attack Type'] = df['Attack Type'].apply(lambda x: 'BENIGN' if x == 'BENIGN' else 'ATTACK')
    le = LabelEncoder()
    df['Attack Type'] = le.fit_transform(df['Attack Type'])  # BENIGN=0, ATTACK=1

    # Separate classes
    df_benign = df[df['Attack Type'] == 0]
    df_attack = df[df['Attack Type'] == 1]

    # Get minimum sample count safely
    test_size = min(len(df_benign), len(df_attack), 100000)

    if test_size == 0:
        raise ValueError("⚠️ Not enough samples in one of the classes to build a test set.")

    # Sample equal size from both classes
    benign_test = df_benign.sample(n=test_size, random_state=42)
    attack_test = df_attack.sample(n=test_size, random_state=42)

    # Remaining for training
    df_benign_train = df_benign.drop(benign_test.index)
    df_attack_train = df_attack.drop(attack_test.index)
    df_train = pd.concat([df_benign_train, df_attack_train]).sample(frac=1, random_state=42)
    df_test = pd.concat([benign_test, attack_test]).sample(frac=1, random_state=42)

    # Features and target
    X_train = df_train.drop(columns=["Attack Type"])
    y_train = df_train["Attack Type"]
    X_test = df_test.drop(columns=["Attack Type"])
    y_test = df_test["Attack Type"]

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("✅ Preprocessing Complete!")
    print(f"Training Set: {X_train_scaled.shape}, Test Set: {X_test_scaled.shape}")
    print("Label distribution in Test Set:\n", y_test.value_counts())

    return X_train_scaled, X_test_scaled, y_train, y_test
