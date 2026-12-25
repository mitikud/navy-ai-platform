from navy_ai.feature_pipeline import (
    FeaturePipeline,
    ScalingMethod
)

from navy_ai.correlation_math import (
    correlation_matrix
)

def main():

    training_data = {

        "age": [
            25, 35, 45, 55
        ],

        "annual_income": [
            45000, 75000, 110000, 150000
        ],

        "credit_score": [
            620, 700, 750, 800
        ],

        "monthly_spending": [
            1000, 2000, 3000, 20000
        ]
    }

    test_data = {

        "age": [40],

        "annual_income": [90000],

        "credit_score": [720],

        "monthly_spending": [2500]
    }

    configuration = {

        "age": ScalingMethod.MIN_MAX,

        "annual_income": ScalingMethod.STANDARD,

        "credit_score": ScalingMethod.MIN_MAX,

        "monthly_spending": ScalingMethod.ROBUST
    }

    pipeline = FeaturePipeline(configuration)

    scaled_training = pipeline.fit_transform(
        training_data
    )

    scaled_test = pipeline.transform(
        test_data
    )

    print("\n--- Feature Names ---")

    print(pipeline.feature_names)

    print("\n--- Training Matrix ---")

    for row in pipeline.to_matrix(scaled_training):

        print([
            round(value, 4)
            for value in row
        ])

    print("\n--- Test Matrix ---")

    for row in pipeline.to_matrix(scaled_test):

        print([
            round(value, 4)
            for value in row
        ])

    print("\n--- Recovered Test Data ---")

    print(
        pipeline.inverse_transform(scaled_test)
    )

    print("\n--- Correlation Matrix ---")

    correlations = correlation_matrix(
        training_data
    )

    for feature, relationships in correlations.items():

        print(feature)

        for name, value in relationships.items():

            print(f"  {name}: {value:.4f}")

if __name__ == "__main__":

    main()