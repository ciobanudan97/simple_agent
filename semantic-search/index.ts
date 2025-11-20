import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OpenAIEmbeddings } from "@langchain/openai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

const embeddings = new OpenAIEmbeddings({
    model: "text-embedding-3-large"
});

const loader = new PDFLoader("./nke-10k-2023.pdf");

const docs = await loader.load();

const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
});

const allSplits = await textSplitter.splitDocuments(docs);

const vectorStore = new MemoryVectorStore(embeddings);

await vectorStore.addDocuments(allSplits);

const embedding = await embeddings.embedQuery(
    "What was Nike's revenue in 2023?"
);

const results1 = await vectorStore.similaritySearchVectorWithScore(
    embedding,
    1
);

console.log(results1[0]);