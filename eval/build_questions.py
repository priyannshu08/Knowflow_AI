"""Curated benchmark questions bound to actual ingested section metadata."""

from __future__ import annotations

import json

from src.config import ROOT
from src.utils import read_jsonl, write_json

SPECS = [
    ("How do I instantiate the FastAPI application object?", "tutorial/first-steps/", "step-2-create-a-fastapi-instance", "Import FastAPI and create app = FastAPI()."),
    ("How is a GET path operation declared with a decorator?", "tutorial/first-steps/", "define-a-path-operation-decorator", "Use @app.get() with a path above the function."),
    ("How are integer path parameters parsed and validated?", "tutorial/path-params/", "path-parameters-with-types", "Annotate the path parameter as int."),
    ("Why should a fixed path be declared before a parameterized path?", "tutorial/path-params/", "order-matters", "Routes are evaluated in declaration order."),
    ("How do Enum members constrain a path parameter's accepted values?", "tutorial/path-params/", "predefined-values", "Use a string Enum type for predefined path values."),
    ("What makes a non-path function argument a query parameter?", "tutorial/query-params/", "query-parameters", "Function parameters not in the path are interpreted as query parameters."),
    ("How can a query parameter be optional with a None default?", "tutorial/query-params/", "optional-parameters", "Declare an optional type and assign None as its default."),
    ("What does FastAPI do with a boolean query parameter?", "tutorial/query-params/", "query-parameter-type-conversion", "It converts supported text values into a Python boolean."),
    ("How do I declare the schema of a JSON request body?", "tutorial/body/", "create-your-data-model", "Declare a Pydantic BaseModel with typed fields."),
    ("How can a handler receive path, query and body values together?", "tutorial/body/", "request-body-path-query-parameters", "FastAPI distinguishes path parameters, simple query values and Pydantic body models."),
    ("How can I cap the length of a string query parameter?", "tutorial/query-params-str-validations/", "add-query-to-annotated-in-the-q-parameter", "Use Annotated with Query(max_length=...)."),
    ("How do I set numeric bounds on a path parameter?", "tutorial/path-params-numeric-validations/", "number-validations-greater-than-or-equal", "Use Path with ge or other numeric bounds."),
    ("How can I accept several Pydantic models in a request body?", "tutorial/body-multiple-params/", "multiple-body-parameters", "Declare multiple body model parameters; parameter names become body keys."),
    ("How are validation constraints attached to model fields?", "tutorial/body-fields/", "declare-model-attributes", "Use Pydantic Field to attach constraints to model attributes."),
    ("How can a request model contain a nested model?", "tutorial/body-nested-models/", "nested-models", "Use another Pydantic model as an attribute's type."),
    ("How are incoming cookies declared in a path operation?", "tutorial/cookie-params/", "declare-cookie-parameters", "Use Cookie for cookie parameters."),
    ("How do I declare an HTTP header parameter?", "tutorial/header-params/", "declare-header-parameters", "Use Header for header parameters."),
    ("Why should a response model exclude password fields?", "tutorial/response-model/", "return-the-same-input-data", "Returning the input model can leak the password; use an output model."),
    ("What does response_model do to output data?", "tutorial/response-model/", "response-model-parameter", "It validates, documents, converts and filters output according to the response schema."),
    ("How can a route return HTTP 201 by default?", "tutorial/response-status-code/", "response-status-code", "Set status_code=201 on the path operation decorator."),
    ("How do I receive HTML form fields?", "tutorial/request-forms/", "define-form-parameters", "Declare form parameters using Form and install python-multipart."),
    ("What are the advantages of UploadFile over bytes?", "tutorial/request-files/", "uploadfile", "UploadFile uses a spooled file and exposes metadata and async file methods."),
    ("How do I return a not-found error from a handler?", "tutorial/handling-errors/", "raise-an-httpexception-in-your-code", "Raise HTTPException with status_code=404 and a detail."),
    ("How can I register a custom exception handler?", "tutorial/handling-errors/", "install-custom-exception-handlers", "Register a function with app.exception_handler for the exception type."),
    ("What does jsonable_encoder produce for JSON storage?", "tutorial/encoder/", "using-the-jsonable-encoder", "It converts values such as models and datetime into JSON-compatible Python structures."),
    ("How is a reusable dependency attached using Depends?", "tutorial/dependencies/", "declare-the-dependency-in-the-dependant", "Declare Depends with the dependency callable in the dependant's parameters."),
    ("How can one dependency use another dependency?", "tutorial/dependencies/sub-dependencies/", "second-dependency-dependable-and-dependant", "Dependencies can declare sub-dependencies through Depends."),
    ("How can dependencies run without passing their values to a route?", "tutorial/dependencies/dependencies-in-path-operation-decorators/", "add-dependencies-to-the-path-operation-decorator", "Pass Depends objects in the decorator's dependencies list."),
    ("How can I attach a dependency to every application route?", "tutorial/dependencies/global-dependencies/", "global-dependencies", "Pass a dependencies list to FastAPI()."),
    ("How does a yield dependency perform cleanup?", "tutorial/dependencies/dependencies-with-yield/", "a-database-dependency-with-yield", "Yield the resource; cleanup after yield runs when the dependency exits."),
    ("How does OAuth2PasswordBearer extract a bearer token?", "tutorial/security/first-steps/", "what-it-does", "It reads the Authorization header and extracts the Bearer token or returns an error."),
    ("How can I obtain the current user through dependencies?", "tutorial/security/get-current-user/", "create-a-get-current-user-dependency", "Create a get_current_user dependency that depends on the token extraction dependency."),
    ("Where does middleware execute relative to the request handler?", "tutorial/middleware/", "middleware", "Middleware runs before the handler and can process the response afterward."),
    ("How do I explicitly allow browser origins with CORS?", "tutorial/cors/", "use-corsmiddleware", "Add CORSMiddleware and configure allow_origins."),
    ("How do I schedule a task to run after sending the response?", "tutorial/background-tasks/", "add-the-background-task", "Call add_task on BackgroundTasks with the callable and arguments."),
    ("How do I organize routes in separate APIRouter modules?", "tutorial/bigger-applications/", "apirouter", "Create APIRouter instances in modules and include them in the main application."),
    ("How do I mount a directory of static files?", "tutorial/static-files/", "use-staticfiles", "Mount StaticFiles with a directory and URL path."),
    ("How is TestClient used to test a FastAPI endpoint?", "tutorial/testing/", "using-testclient", "Instantiate TestClient(app), call HTTP methods and assert response values."),
    ("How do I override a dependency during a test?", "advanced/testing-dependencies/", "use-the-app-dependency-overrides-attribute", "Map the original dependency to an override callable in app.dependency_overrides."),
    ("How can application settings be loaded from environment variables?", "advanced/settings/", "create-the-settings-object", "Use a Pydantic Settings object whose fields are populated from environment variables."),
    ("How do I manage startup and shutdown with lifespan?", "advanced/events/", "lifespan", "Use an async context manager and pass it as the lifespan argument to FastAPI."),
    ("How can I start several Uvicorn worker processes?", "deployment/server-workers/", "multiple-workers", "Use the --workers option with a suitable worker count."),
]
NEGATIVES = [
    ("What is the exact current price of palladium on the London market?", "palladium", "Live commodity prices are outside the FastAPI documentation."),
    ("How do I enable FastAPI's built-in automatic_invoice_settlement option?", "automatic_invoice_settlement", "FastAPI has no documented built-in invoice-settlement option."),
    ("Which FastAPI decorator automatically proves an endpoint is GDPR compliant?", "proves an endpoint", "Documentation does not define a decorator that proves legal compliance."),
    ("What is the official FastAPI setting named redis_cluster_self_heal?", "redis_cluster_self_heal", "No such built-in Redis cluster repair setting is documented."),
    ("How can I set FastAPI's request_time_machine parameter to replay future requests?", "request_time_machine", "The named parameter is fictional and future requests cannot be replayed."),
    ("What is the full text of the poem Ozymandias?", "ozymandias", "Literary text is outside this documentation corpus."),
    ("What does FastAPI's native kafka_transaction_coordinator argument do?", "kafka_transaction_coordinator", "No native Kafka transaction coordinator argument is documented."),
    ("How do I activate automatic_quantum_encryption in FastAPI?", "automatic_quantum_encryption", "The named built-in encryption feature is fictional."),
]


def build() -> None:
    chunks = read_jsonl(ROOT / "data/processed/chunks.jsonl")
    rows, missing = [], []
    for index, (question, page, anchor, answer) in enumerate(SPECS, 1):
        url = "https://fastapi.tiangolo.com/" + page
        matches = [chunk for chunk in chunks if chunk["section_url"] == url + "#" + anchor]
        if not matches:
            missing.append({"question": index, "page": page, "wanted": anchor,
                            "available": sorted({chunk["section_url"].split("#")[-1] for chunk in chunks if chunk["source_url"] == url})})
            continue
        rows.append({"id": index, "question": question, "answerable": True, "expected_source_page": url,
                     "expected_section": matches[0]["section"], "expected_section_url": matches[0]["section_url"], "expected_answer": answer})
    if missing:
        print(json.dumps(missing, indent=2))
        raise SystemExit("Correct the curated section anchors before finalizing")
    corpus = "\n".join(chunk["content"] for chunk in chunks).lower()
    for index, (question, keyword, reason) in enumerate(NEGATIVES, 43):
        if keyword in corpus:
            raise ValueError(f"Negative keyword found: {keyword}")
        rows.append({"id": index, "question": question, "answerable": False, "expected_source_page": None,
                     "expected_section": None, "expected_section_url": None, "expected_answer": "Not found in the docs",
                     "unsupported_reason": reason, "audit_keyword": keyword})
    assert len(rows) == 50 and sum(row["answerable"] for row in rows) == 42
    write_json(ROOT / "eval/eval_questions.json", rows)
    print("Wrote 42 answerable and 8 unanswerable questions with ingested section metadata")


if __name__ == "__main__":
    build()