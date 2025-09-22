using System;
using System.IO;

namespace Recommender.Data
{
    public class MtxToCsvConverter
    {
        public static void Convert(string inputPath, string outputPath)
        {
            using (var reader = new StreamReader(inputPath))
            using (var writer = new StreamWriter(outputPath))
            {
                string line;
                bool inDataSection = false;

                writer.WriteLine("ProductID,CombinedProductID,Label");

                while ((line = reader.ReadLine()) != null)
                {
                    line = line.Trim();

                    if (line.StartsWith("%") || line == "")
                        continue;

                    if (!inDataSection)
                    {
                        inDataSection = true;
                        continue;
                    }

                    var parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length >= 2)
                    {
                        string relatedProductId = parts[0];
                        string productId = parts[1];
                        writer.WriteLine($"{productId},{relatedProductId},1");
                    }
                }
            }

            Console.WriteLine("File transformed: " + outputPath);
        }
    }
}
