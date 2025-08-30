import json
import numpy as np
from neural_network_framework import (
    HardCodedNeuralNetwork,
    SimpleTextProcessor,
    CustomLabelEncoder,
    CustomStandardScaler
)
from collections import Counter

def load_and_preprocess_data(filepath='train.jsonl'):
    print("Loading dataset...")
    features = []
    labels = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            msgs = data['messages']
            senders = data.get('speakers', [None]*len(msgs))
            receivers = data.get('receivers', [None]*len(msgs))
            years = data.get('years', [None]*len(msgs))
            seasons = data.get('seasons', [None]*len(msgs))
            game_scores = data.get('game_score', [None]*len(msgs))
            game_score_deltas = data.get('game_score_delta', [None]*len(msgs))
            msg_numbers = list(range(len(msgs)))
            sender_labels = data['sender_labels']

            for i in range(len(msgs)):
                features.append({
                    'message': msgs[i],
                    'message_number': msg_numbers[i],
                    'year': years[i],
                    'season': seasons[i],
                    'country_sending': senders[i],
                    'country_receiving': receivers[i],
                    'game_score': game_scores[i],
                    'game_score_delta': game_score_deltas[i],
                })
                labels.append(int(sender_labels[i]))

    print(f"Loaded {len(features)} samples")

    print("Processing text features...")
    texts = [f['message'] for f in features]
    text_processor = SimpleTextProcessor(vocab_size=5000, max_features=50)
    X_text = text_processor.fit_transform(texts)

    print("Processing numerical features...")
    def encode_column(col):
        le = CustomLabelEncoder()
        return le.fit_transform([f[col] if f[col] is not None else '' for f in features])

    msg_numbers = np.array([f['message_number'] for f in features]).reshape(-1, 1)
    years = encode_column('year').reshape(-1, 1)
    seasons = encode_column('season').reshape(-1, 1)
    country_sending = encode_column('country_sending').reshape(-1, 1)
    country_receiving = encode_column('country_receiving').reshape(-1, 1)
    game_score = np.array([int(f['game_score']) if f['game_score'] is not None else 0 for f in features]).reshape(-1, 1)
    game_score_delta = np.array([int(f['game_score_delta']) if f['game_score_delta'] is not None and f['game_score_delta'] != 'NOANNOTATION' else 0 for f in features]).reshape(-1, 1)

    scaler = CustomStandardScaler()
    msg_numbers = scaler.fit_transform(msg_numbers)
    game_score = scaler.fit_transform(game_score)
    game_score_delta = scaler.fit_transform(game_score_delta)

    X_other = np.concatenate([msg_numbers, years, seasons, country_sending, country_receiving, game_score, game_score_delta], axis=1)
    X_combined = np.concatenate([X_text, X_other], axis=1)

    print(f"Feature matrix shape: {X_combined.shape}")

    years_data = [f['year'] if f['year'] is not None else '' for f in features]
    most_common_year = Counter(years_data).most_common(1)[0][0]

    seasons_data = [f['season'] if f['season'] is not None else '' for f in features]
    most_common_season = Counter(seasons_data).most_common(1)[0][0]

    sending_data = [f['country_sending'] if f['country_sending'] is not None else '' for f in features]
    most_common_sending = Counter(sending_data).most_common(1)[0][0]

    receiving_data = [f['country_receiving'] if f['country_receiving'] is not None else '' for f in features]
    most_common_receiving = Counter(receiving_data).most_common(1)[0][0]

    return X_combined, np.array(labels), text_processor, scaler, {
        'most_common_year': most_common_year,
        'most_common_season': most_common_season,
        'most_common_sending': most_common_sending,
        'most_common_receiving': most_common_receiving
    }

def classify_user_input(nn, text_processor, scaler, defaults):
    print("\n" + "=" * 60)
    print("CLASSIFY YOUR OWN MESSAGE")
    print("=" * 60)
    print("Enter the details of your diplomatic message for classification:")
    print("(Press Enter to use default values)\n")

    try:
        message = input("Enter your diplomatic message (default: sample diplomatic message): ").strip()
        if not message:
            message = "We propose a diplomatic meeting to discuss the current crisis situation."

        message_number = 0
        while True:
            try:
                msg_num_input = input("Message number (default: 0): ").strip()
                if not msg_num_input:
                    break
                message_number = int(msg_num_input)
                break
            except ValueError:
                print("Please enter a valid number or press Enter for default.")

        year = input(f"Year (default: '{defaults['most_common_year']}'): ").strip()
        if not year:
            year = defaults['most_common_year']

        season = input(f"Season (default: '{defaults['most_common_season']}'): ").strip()
        if not season:
            season = defaults['most_common_season']

        country_sending = input(f"Sending country (default: '{defaults['most_common_sending']}'): ").strip()
        if not country_sending:
            country_sending = defaults['most_common_sending']

        country_receiving = input(f"Receiving country (default: '{defaults['most_common_receiving']}'): ").strip()
        if not country_receiving:
            country_receiving = defaults['most_common_receiving']

        game_score = 50
        while True:
            try:
                score_input = input("Game score (default: 50): ").strip()
                if not score_input:
                    break
                game_score = int(score_input)
                break
            except ValueError:
                print("Please enter a valid number or press Enter for default.")

        game_score_delta = 5
        while True:
            try:
                delta_input = input("Game score delta (default: 5): ").strip()
                if not delta_input:
                    break
                game_score_delta = int(delta_input)
                break
            except ValueError:
                print("Please enter a valid number or press Enter for default.")

    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        return

    print("\nProcessing your input...")

    feature_dict = {
        'message': message,
        'message_number': message_number,
        'year': year,
        'season': season,
        'country_sending': country_sending,
        'country_receiving': country_receiving,
        'game_score': game_score,
        'game_score_delta': game_score_delta,
    }

    X_text = text_processor.transform([message])

    def encode_single_value(col, value):
        le = CustomLabelEncoder()
        training_values = [feature_dict[col] if feature_dict[col] is not None else '' for _ in range(10)]
        le.fit_transform(training_values)
        return le.transform([value if value is not None else ''])[0]

    msg_num = np.array([message_number]).reshape(-1, 1)
    year_enc = np.array([encode_single_value('year', year)]).reshape(-1, 1)
    season_enc = np.array([encode_single_value('season', season)]).reshape(-1, 1)
    country_send_enc = np.array([encode_single_value('country_sending', country_sending)]).reshape(-1, 1)
    country_recv_enc = np.array([encode_single_value('country_receiving', country_receiving)]).reshape(-1, 1)
    game_score_arr = np.array([game_score]).reshape(-1, 1)
    game_score_delta_arr = np.array([game_score_delta]).reshape(-1, 1)

    msg_num_scaled = scaler.transform(msg_num)
    game_score_scaled = scaler.transform(game_score_arr)
    game_score_delta_scaled = scaler.transform(game_score_delta_arr)

    X_other = np.concatenate([
        msg_num_scaled,
        year_enc,
        season_enc,
        country_send_enc,
        country_recv_enc,
        game_score_scaled,
        game_score_delta_scaled
    ], axis=1)

    X_input = np.concatenate([X_text, X_other], axis=1)

    prediction_prob = nn.predict(X_input)[0][0]
    prediction_class = 1 if prediction_prob > 0.5 else 0

    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULT")
    print("=" * 60)
    print(f"Message: {message}")
    print(f"Message Number: {message_number}")
    print(f"Year: {year}")
    print(f"Season: {season}")
    print(f"From: {country_sending}")
    print(f"To: {country_receiving}")
    print(f"Game Score: {game_score}")
    print(f"Score Delta: {game_score_delta}")
    print()
    print(f"Prediction: {'TRUTH' if prediction_class == 1 else 'DECEPTION'}")
    print(f"Confidence: {prediction_prob:.4f} (probability of being truth)")
    print(f"Class: {prediction_class} ({'Truthful' if prediction_class == 1 else 'Deceptive'})")

    if prediction_class == 1:
        print("This message is classified as TRUTHFUL")
    else:
        print("This message is classified as DECEPTIVE")

    if prediction_prob > 0.8:
        print("High confidence prediction")
    elif prediction_prob > 0.6:
        print("Moderate confidence prediction")
    else:
        print("Low confidence prediction")

def interactive_menu(nn, text_processor, scaler, defaults):
    while True:
        print("\n" + "=" * 60)
        print("INTERACTIVE MENU")
        print("=" * 60)
        print("1. Classify a new message")
        print("2. Exit")
        print()

        choice = input("Enter your choice (1-2): ").strip()

        if choice == '1':
            classify_user_input(nn, text_processor, scaler, defaults)
        elif choice == '2':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1 or 2.")

def main():
    print("=" * 60)
    print("NEURAL NETWORK CLASS WEIGHT CONFIGURATION")
    print("=" * 60)
    print("Enter class weights directly (higher weight = more importance)")
    print("Recommended: Class 0 (minority): 1.0-5.0, Class 1 (majority): 0.1-1.0")
    print()

    try:
        class_0_weight = float(input("Enter weight for Class 0 (minority class): ").strip())
        class_1_weight = float(input("Enter weight for Class 1 (majority class): ").strip())

        if class_0_weight <= 0 or class_1_weight <= 0:
            print(" Error: Weights must be positive numbers!")
            return

        class_weights = {0: class_0_weight, 1: class_1_weight}

    except ValueError:
        print(" Error: Please enter valid numbers!")
        return

    print(f"\n Using class weights: {class_weights}")
    print(f"   Class 0 weight: {class_0_weight}")
    print(f"   Class 1 weight: {class_1_weight}")
    print(f"   Weight ratio (Class 0/Class 1): {class_0_weight/class_1_weight:.2f}")

    print("\n" + "=" * 60)
    print("OVERSAMPLING CONFIGURATION")
    print("=" * 60)
    print("Oversampling duplicates minority class samples to balance the dataset")
    print("Recommended: 0.1-0.3 (10%-30% minority class ratio)")

    try:
        oversample_ratio = float(input("Enter oversampling ratio (0.0-0.5, 0.0 = no oversampling): ").strip())

        if oversample_ratio < 0 or oversample_ratio > 0.5:
            print("Error: Oversampling ratio must be between 0.0 and 0.5!")
            return

    except ValueError:
        print("Error: Please enter a valid number!")
        return

    print(f"\nUsing oversampling ratio: {oversample_ratio}")

    X, y, text_processor, scaler, defaults = load_and_preprocess_data('C:\\Users\\rohan\\Desktop\\train.jsonl')

    input_size = X.shape[1]
    nn = HardCodedNeuralNetwork(
        input_size=input_size,
        hidden_sizes=[32, 16],
        output_size=1,
        learning_rate=0.0001,
        use_focal_loss=True
    )

    print("\n" + "=" * 60)
    print("TRAINING NEURAL NETWORK")
    print("=" * 60)
    nn.train(
        X, y,
        epochs=20,
        batch_size=32,
        class_weights=class_weights,
        handle_imbalance=True,
        oversample_ratio=oversample_ratio,
        verbose=True
    )

    print("\nEvaluating model...")
    y_pred_probs = nn.predict(X)
    y_pred = (y_pred_probs.flatten() > 0.5).astype(int)

    accuracy_class_0 = np.mean(y_pred[y == 0] == 0) if np.sum(y == 0) > 0 else 0
    accuracy_class_1 = np.mean(y_pred[y == 1] == 1) if np.sum(y == 1) > 0 else 0

    tp = np.sum((y_pred == 1) & (y == 1))
    tn = np.sum((y_pred == 0) & (y == 0))
    fp = np.sum((y_pred == 1) & (y == 0))
    fn = np.sum((y_pred == 0) & (y == 1))

    precision_0 = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_0 = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_0 = 2 * precision_0 * recall_0 / (precision_0 + recall_0) if (precision_0 + recall_0) > 0 else 0

    precision_1 = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_1 = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_1 = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) > 0 else 0

    macro_f1 = (f1_0 + f1_1) / 2

    print(f"Class 0 Accuracy: {accuracy_class_0:.4f}")
    print(f"Class 1 Accuracy: {accuracy_class_1:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nTraining complete!")

    interactive_menu(nn, text_processor, scaler, defaults)

    return nn, text_processor, scaler, defaults

if __name__ == "__main__":
    model, text_processor, scaler, defaults = main()
