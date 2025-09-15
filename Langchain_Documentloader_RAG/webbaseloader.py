from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task='text-generation',
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm = llm)
parser = StrOutputParser()

prompt = PromptTemplate(
    template="Write a Answer of this {question} from following {text}",
    input_variables=['question', 'text']
)

url = "https://www.daraz.com.np/products/apple-iphone-16-pro-max-69-inch-super-retina-xdr-oled-display-a18-chip-pro-camera-system-i164897694-s1181305969.html?c=&channelLpJumpArgs=&clickTrackInfo=query%253A%253Bnid%253A164897694%253Bsrc%253ALazadaMainSrp%253Brn%253A48b1e5e1f9036a26aa9e3589853293c7%253Bregion%253Anp%253Bsku%253A164897694_NP%253Bprice%253A207000%253Bclient%253Adesktop%253Bsupplier_id%253A900157560206%253Bbiz_source%253Ah5_external%253Bslot%253A4%253Butlog_bucket_id%253A470687%253Basc_category_id%253A3%253Bitem_id%253A164897694%253Bsku_id%253A1181305969%253Bshop_id%253A94016%253BtemplateInfo%253A-1_A3_C%25231103_L%2523&freeshipping=0&fs_ab=1&fuse_fs=&lang=en&location=Bagmati%20Province&price=2.07E%205&priceCompare=skuId%3A1181305969%3Bsource%3Alazada-search-voucher%3Bsn%3A48b1e5e1f9036a26aa9e3589853293c7%3BoriginPrice%3A20700000%3BdisplayPrice%3A20700000%3BsinglePromotionId%3A-1%3BsingleToolCode%3AmockedSalePrice%3BvoucherPricePlugin%3A0%3Btimestamp%3A1757907178001&ratingscore=5.0&request_id=48b1e5e1f9036a26aa9e3589853293c7&review=6&sale=11&search=1&source=search&spm=a2a0e.searchlistcategory.list.4&stock=1"
loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser

result = chain.invoke({'question': 'Can we share me about the features of this product??','text':docs[0].page_content})
print(result)
# print(docs[0].metadata)
# print(docs)