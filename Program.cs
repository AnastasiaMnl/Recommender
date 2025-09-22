using Recommender.Data;
using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using Microsoft.ML.Trainers;

class Program
{
    static void Main(string[] args)
    {
        string inputFile = "Data/amazon_dataset.mtx";
            string outputFile = "Data/output.csv";

            MtxToCsvConverter.Convert(inputFile, outputFile);
        
        // create a machine learning context
        var context = new MLContext();

        // load the dataset in memory
        Console.WriteLine("Loading data...");
        var data = context.Data.LoadFromTextFile<ProductPair>(
            path: "Data/output.csv",
            hasHeader: true,
            separatorChar: ',');

        var trainTestData = context.Data.TrainTestSplit(data, testFraction: 0.2);
        var trainSet = trainTestData.TrainSet;
        var testSet = trainTestData.TestSet;

        // Define trainer options
        var pipeline = context.Transforms.Conversion
            .MapValueToKey("ProductIDEncoded", "ProductID")
            .Append(context.Transforms.Conversion.MapValueToKey("CombinedProductIDEncoded", "CombinedProductID"))
            .Append(context.Recommendation().Trainers.MatrixFactorization(new MatrixFactorizationTrainer.Options
            {
                MatrixColumnIndexColumnName = "ProductIDEncoded",
                MatrixRowIndexColumnName = "CombinedProductIDEncoded",
                LabelColumnName = "Label",
                LossFunction = MatrixFactorizationTrainer.LossFunctionType.SquareLossOneClass,
                Alpha = 0.01f,
                Lambda = 0.025f,
                NumberOfIterations = 30,
                ApproximationRank = 100
            }));

        // Train model
        Console.WriteLine("Training the model...");
        var model = pipeline.Fit(trainSet);

        // Model evaluation
        var predictions = model.Transform(testSet);
        var metrics = context.Regression.Evaluate(predictions);
        Console.WriteLine($"RMSE: {metrics.RootMeanSquaredError:F4}");
        Console.WriteLine($"MAE: {metrics.MeanAbsoluteError:F4}");

        // Test one prediction
        var predictionEngine = context.Model.CreatePredictionEngine<ProductPair, ProductPrediction>(model);

        var prediction = predictionEngine.Predict(new ProductPair
        {
            ProductID = 3,             // Replace with real ProductID from your dataset
            CombinedProductID = 60502  // Replace with real co-purchased IDs
        });

        Console.WriteLine($"Predicted score for 3 → 60502 : {prediction.Score:F4}");
        
        Console.WriteLine("Calculating the top 5 products for product 3...");

        int targetProductID = 3;
        int topN = 5;

        // Εύρος IDs — αν ξέρεις το μέγιστο ProductID στο dataset, βάλε εκείνο
        int maxProductID = 75149;

        // Υπολογίζει score για κάθε πιθανό προϊόν
        var top5 = (from m in Enumerable.Range(1, maxProductID)
                    let p = predictionEngine.Predict(
                        new ProductPair()
                        {
                            ProductID = targetProductID,
                            CombinedProductID = m
                        })
                    orderby p.Score descending
                    select (ProductID: m, Score: p.Score)).Take(topN);
      
        // Εκτύπωση
        foreach (var t in top5)
            Console.WriteLine($"  Score: {t.Score:F4}  → ProductID: {t.ProductID}");


    }
}
