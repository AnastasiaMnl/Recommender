using Microsoft.ML.Data;

namespace Recommender.Data
{
    public class ProductPair
    {
        [LoadColumn(0)]
        public float ProductID;

        [LoadColumn(1)]
        public float CombinedProductID;

        [LoadColumn(2)]
        public float Label;  // always 1
    }
}
