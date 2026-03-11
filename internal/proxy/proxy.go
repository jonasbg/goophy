// Package proxy provides a reverse proxy for Ollama API
package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"time"
)

// OllamaProxy represents a proxy server for Ollama API
type OllamaProxy struct {
	port      string
	targetURL *url.URL
	apiKey    string
	server    *http.Server
	models    *modelCatalogCache
}

// NewOllamaProxy creates a new Ollama proxy
func NewOllamaProxy(port, targetURL, apiKey string) (*OllamaProxy, error) {
	// Add http:// prefix if no protocol is specified
	if !strings.HasPrefix(targetURL, "http://") && !strings.HasPrefix(targetURL, "https://") {
		targetURL = "http://" + targetURL
		log.Printf("No protocol specified in OLLAMA_ENDPOINT, using: %s", targetURL)
	}

	// Parse the target URL
	target, err := url.Parse(targetURL)
	if err != nil {
		return nil, fmt.Errorf("invalid target URL: %v", err)
	}

	return &OllamaProxy{
		port:      port,
		targetURL: target,
		apiKey:    apiKey,
		models:    newModelCatalogCache(30 * time.Second),
	}, nil
}

// Start starts the proxy server
func (p *OllamaProxy) Start() error {
	// Log configuration
	log.Printf("Starting Ollama proxy server on port %s", p.port)
	log.Printf("Forwarding requests to: %s", p.targetURL.String())
	if p.apiKey != "" {
		log.Print("API Key authentication enabled")
	}

	// Create a reverse proxy
	proxy := httputil.NewSingleHostReverseProxy(p.targetURL)

	// Customize the director function to add our authorization header and fix path issues
	originalDirector := proxy.Director
	proxy.Director = func(req *http.Request) {
		// Store original path before the original director modifies it
		originalPath := req.URL.Path

		// Call the original director
		originalDirector(req)

		// Set the Host header to the target host
		req.Host = p.targetURL.Host

		// Add the Authorization header if API key is set
		if p.apiKey != "" {
			req.Header.Set("Authorization", fmt.Sprintf("Bearer %s", p.apiKey))
		}

		// Fix path handling issues
		// First, normalize paths by removing trailing slashes
		targetPath := strings.TrimSuffix(p.targetURL.Path, "/")

		// Special handling for Ollama paths
		if strings.HasPrefix(originalPath, "/ollama/") {
			// Case 1: Request path starts with /ollama/
			if strings.HasSuffix(targetPath, "/ollama") {
				// If target already ends with /ollama, remove the /ollama prefix from request to prevent duplication
				req.URL.Path = strings.Replace(originalPath, "/ollama", "", 1)
			} else if targetPath == "" {
				// If target doesn't have a specific path, preserve the /ollama prefix
				req.URL.Path = originalPath
			}
		} else if strings.HasPrefix(originalPath, "/") && !strings.HasPrefix(originalPath, "/ollama") {
			// Case 2: Normal path without /ollama prefix
			if strings.HasSuffix(targetPath, "/ollama") {
				// If target has /ollama but request doesn't, add it
				req.URL.Path = "/ollama" + originalPath
			}
		}

		// Clean up any double slashes that might have been created
		req.URL.Path = strings.Replace(req.URL.Path, "//", "/", -1)

		// Log the final forwarded URL
		log.Printf("%s %s -> %s://%s%s",
			req.Method,
			originalPath,
			p.targetURL.Scheme,
			p.targetURL.Host,
			req.URL.Path)
	}

	// Create a custom transport that preserves the original request and modifies specific responses
	proxy.Transport = &customTransport{
		originalPath: "",
		maxRedirects: 10, // Default to 10 redirects, which is Go's default
		targetURL:    p.targetURL,
		models:       p.models,
	}

	// Create a handler function
	handler := func(w http.ResponseWriter, r *http.Request) {
		// Store the original path for response processing
		if transport, ok := proxy.Transport.(*customTransport); ok {
			transport.originalPath = r.URL.Path
		}

		// For request bodies that may contain model names, read, modify and restore the body
		if (r.Method == "POST" || r.Method == "DELETE") && (strings.HasSuffix(r.URL.Path, "/api/run") ||
			strings.HasSuffix(r.URL.Path, "/api/chat") ||
			strings.HasSuffix(r.URL.Path, "/api/chat/completions") ||
			strings.HasSuffix(r.URL.Path, "/api/generate") ||
			strings.HasSuffix(r.URL.Path, "/api/embeddings") ||
			strings.HasSuffix(r.URL.Path, "/api/message") ||
			strings.HasSuffix(r.URL.Path, "/api/v1/messages") ||
			strings.HasSuffix(r.URL.Path, "/api/delete") ||
			strings.HasSuffix(r.URL.Path, "/api/show")) {
			if r.Body != nil {
				// Read the body
				bodyBytes, err := io.ReadAll(r.Body)
				r.Body.Close()

				if err == nil {
					// Parse JSON to find and update model field
					var bodyJSON map[string]interface{}
					if err := json.Unmarshal(bodyBytes, &bodyJSON); err == nil {
						// Track if we modified anything
						modified := false

						// Check for "name" field
						if modelName, ok := bodyJSON["name"].(string); ok {
							updatedModelName := addDefaultTagToModel(modelName)
							if modelName != updatedModelName {
								bodyJSON["name"] = updatedModelName
								log.Printf("Updated model in body (name field): %s -> %s", modelName, updatedModelName)
								modified = true
							}
						}

						// Check for "model" field
						if modelName, ok := bodyJSON["model"].(string); ok {
							updatedModelName := addDefaultTagToModel(modelName)
							if modelName != updatedModelName {
								bodyJSON["model"] = updatedModelName
								log.Printf("Updated model in body (model field): %s -> %s", modelName, updatedModelName)
								modified = true
							}
						}

						// Special handling for /api/show endpoint - Ollama expects "name" instead of "model"
						if strings.HasSuffix(r.URL.Path, "/api/show") {
							// Check if we have a model field but no name field
							if modelName, ok := bodyJSON["model"].(string); ok {
								if _, hasName := bodyJSON["name"]; !hasName {
									bodyJSON["name"] = modelName
									delete(bodyJSON, "model") // Remove the model field to avoid confusion
									log.Printf("Transformed field for /api/show: 'model' -> 'name': %s", modelName)
									modified = true
								}
							}
						}

						// Restore the body - use modified JSON if we made changes, otherwise use original bytes
						if modified {
							modifiedBody, err := json.Marshal(bodyJSON)
							if err == nil {
								r.Body = io.NopCloser(bytes.NewReader(modifiedBody))
								// Update Content-Length header to match the new body size
								r.ContentLength = int64(len(modifiedBody))
								r.Header.Set("Content-Length", fmt.Sprintf("%d", len(modifiedBody)))
							} else {
								// If marshaling fails, fall back to original bytes
								r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
							}
						} else {
							// No modifications, use original bytes
							r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
						}
					} else {
						// If JSON parsing failed, restore with original bytes
						r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
					}
				}
			}
		}

		// Handle preflight CORS requests
		if r.Method == http.MethodOptions {
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "*")
			w.WriteHeader(http.StatusOK)
			return
		}

		// Add CORS headers for all responses
		w.Header().Set("Access-Control-Allow-Origin", "*")

		// Use the proxy to serve the request
		proxy.ServeHTTP(w, r)
	}

	// Create the server
	p.server = &http.Server{
		Addr:    ":" + p.port,
		Handler: http.HandlerFunc(handler),
	}

	// Start the server (this will block until the server is stopped)
	log.Printf("Ollama proxy server started at http://localhost:%s", p.port)
	return p.server.ListenAndServe()
}

// Stop stops the proxy server
func (p *OllamaProxy) Stop() error {
	if p.server != nil {
		return p.server.Close()
	}
	return nil
}

// Custom transport to preserve the original request and modify specific responses
type customTransport struct {
	originalPath string
	maxRedirects int // Maximum number of redirects to follow
	targetURL    *url.URL
	models       *modelCatalogCache
}

func (t *customTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	// Create a redirect-enabled client for following redirects
	client := &http.Client{
		Transport: http.DefaultTransport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			// Log the redirect
			if len(via) > 0 {
				log.Printf("Following redirect: %s -> %s", via[len(via)-1].URL.String(), req.URL.String())
			}

			// Stop after maxRedirects
			if len(via) >= t.maxRedirects {
				return fmt.Errorf("stopped after %d redirects", t.maxRedirects)
			}

			// Copy headers from the original request
			for key, vals := range via[0].Header {
				// Skip headers that are set by the Go stdlib
				if key == "Authorization" || key == "User-Agent" || key == "Content-Length" {
					continue
				}
				req.Header[key] = vals
			}

			return nil
		},
	}

	// Create a clean request without the RequestURI field
	// which isn't allowed in client requests
	newReq, err := http.NewRequest(req.Method, req.URL.String(), req.Body)
	if err != nil {
		return nil, fmt.Errorf("error creating clean request: %w", err)
	}

	// Copy all headers from the original request
	for key, vals := range req.Header {
		newReq.Header[key] = vals
	}

	// Store original body for potential reuse
	var originalBody []byte
	if req.Body != nil && requestMayContainModel(req.Method, req.URL.Path) {
		// Read and store the body for model name extraction and request retry
		originalBody, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, fmt.Errorf("error reading request body: %w", err)
		}
		req.Body.Close()

		// Replace the body for the current request
		newReq.Body = io.NopCloser(bytes.NewReader(originalBody))
		newReq.ContentLength = int64(len(originalBody))
		newReq.Header.Set("Content-Length", fmt.Sprintf("%d", len(originalBody)))
	}

	// Execute the request using our client
	resp, err := client.Do(newReq)
	if err != nil {
		return nil, err
	}

	// Log the response status
	log.Printf("%s %s -> %d", req.Method, req.URL.Path, resp.StatusCode)

	// Read non-success responses so we can inspect and optionally retry.
	if resp.StatusCode != http.StatusOK && originalBody != nil {
		respBody, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			log.Printf("Error reading error response body: %v", err)
			resp.Body = io.NopCloser(bytes.NewReader(respBody))
			return resp, nil
		}

		if isModelNotFoundResponse(resp.StatusCode, respBody) {
			modelName, err := extractModelName(originalBody)
			if err == nil && modelName != "" {
				if rewrittenBody, rewrittenModel, ok := t.rewriteBodyForKnownModel(client, req, originalBody, modelName); ok {
					log.Printf("Retrying request with rewritten model: %s -> %s", modelName, rewrittenModel)
					retryResp, err := retryRequest(client, req, rewrittenBody)
					if err != nil {
						log.Printf("Error during rewrite retry request: %v", err)
					} else {
						log.Printf("Rewrite retry completed with status: %d", retryResp.StatusCode)
						return retryResp, nil
					}
				}

				if shouldAttemptOllamaPull(req.URL.Path) {
					log.Printf("Model '%s' not found. Attempting to pull the model first...", modelName)
					if err := pullModel(client, req, modelName); err != nil {
						log.Printf("Error during model pull: %v", err)
					} else {
						log.Printf("Successfully pulled model: %s. Retrying original request...", modelName)
						retryResp, err := retryRequest(client, req, originalBody)
						if err != nil {
							log.Printf("Error during retry request: %v", err)
						} else {
							log.Printf("Retry request completed with status: %d", retryResp.StatusCode)
							return retryResp, nil
						}
					}
				}
			}
		}

		resp.Body = io.NopCloser(bytes.NewReader(respBody))
	} else if resp.StatusCode != http.StatusOK {
		// Debug non-200 responses
		// Read the response body for logging
		respBody, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			log.Printf("Error reading error response body: %v", err)
		} else {
			// Log the error response body
			log.Printf("ERROR RESPONSE (%d): %s", resp.StatusCode, string(respBody))
		}
		// Restore the response body so it can be read again by downstream code
		resp.Body = io.NopCloser(bytes.NewReader(respBody))
	}

	// Special handling for the /api/ps endpoint to transform response format
	if strings.HasSuffix(t.originalPath, "/api/ps") && resp.StatusCode == http.StatusOK {
		// Read the original response body
		originalBody, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			return nil, err
		}

		// Transform the response body format
		transformedBody, err := transformPsResponse(originalBody)
		if err != nil {
			// If transformation fails, return original response
			log.Printf("Failed to transform /api/ps response: %v", err)
			resp.Body = io.NopCloser(bytes.NewReader(originalBody))
			return resp, nil
		}

		// Replace the response body with the transformed one
		resp.Body = io.NopCloser(bytes.NewReader(transformedBody))
		resp.ContentLength = int64(len(transformedBody))
		resp.Header.Set("Content-Length", fmt.Sprintf("%d", resp.ContentLength))
		log.Printf("Transformed /api/ps response format")
	}

	return resp, nil
}

func (t *customTransport) rewriteBodyForKnownModel(client *http.Client, req *http.Request, originalBody []byte, originalModel string) ([]byte, string, bool) {
	if !strings.HasPrefix(originalModel, "openai/") {
		return nil, "", false
	}

	strippedModel := strings.TrimPrefix(originalModel, "openai/")
	if strippedModel == "" {
		return nil, "", false
	}

	models, err := t.models.get(client, t.targetURL, modelCatalogAuthHeaders(req.Header))
	if err != nil {
		log.Printf("Unable to refresh backend model catalog: %v", err)
		return nil, "", false
	}

	if models.contains(originalModel) || !models.contains(strippedModel) {
		return nil, "", false
	}

	rewrittenBody, err := rewriteModelNameInBody(originalBody, strippedModel)
	if err != nil {
		log.Printf("Unable to rewrite request body for model retry: %v", err)
		return nil, "", false
	}

	return rewrittenBody, strippedModel, true
}

// transformPsResponse transforms the process response from the nested map format to the expected format
func transformPsResponse(data []byte) ([]byte, error) {
	// Parse the original response
	var originalResponse map[string]interface{}
	if err := json.Unmarshal(data, &originalResponse); err != nil {
		return nil, fmt.Errorf("failed to unmarshal original response: %w", err)
	}

	// Extract all models from all servers and combine them
	var allModels []interface{}
	for _, serverData := range originalResponse {
		if serverDataMap, ok := serverData.(map[string]interface{}); ok {
			if models, ok := serverDataMap["models"].([]interface{}); ok {
				allModels = append(allModels, models...)
			}
		}
	}

	// Create the expected response format
	expectedResponse := map[string]interface{}{
		"models": allModels,
	}

	// Marshal back to JSON
	transformedData, err := json.Marshal(expectedResponse)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal transformed response: %w", err)
	}

	return transformedData, nil
}

// addDefaultTagToModel adds ":latest" to model names that don't have a tag
func addDefaultTagToModel(modelName string) string {
	if modelName == "" {
		return modelName
	}

	if !strings.Contains(modelName, ":") {
		return modelName + ":latest"
	}

	return modelName
}

type modelCatalog map[string]struct{}

func (m modelCatalog) contains(model string) bool {
	_, ok := m[model]
	return ok
}

type modelCatalogCache struct {
	mu        sync.RWMutex
	models    modelCatalog
	expiresAt time.Time
	ttl       time.Duration
}

func newModelCatalogCache(ttl time.Duration) *modelCatalogCache {
	return &modelCatalogCache{ttl: ttl}
}

func (c *modelCatalogCache) get(client *http.Client, baseURL *url.URL, authHeaders map[string]string) (modelCatalog, error) {
	c.mu.RLock()
	if time.Now().Before(c.expiresAt) && len(c.models) > 0 {
		models := c.models
		c.mu.RUnlock()
		return models, nil
	}
	c.mu.RUnlock()

	c.mu.Lock()
	defer c.mu.Unlock()

	if time.Now().Before(c.expiresAt) && len(c.models) > 0 {
		return c.models, nil
	}

	models, err := fetchModelCatalog(client, baseURL, authHeaders)
	if err != nil {
		return nil, err
	}

	c.models = models
	c.expiresAt = time.Now().Add(c.ttl)
	return c.models, nil
}

func fetchModelCatalog(client *http.Client, baseURL *url.URL, authHeaders map[string]string) (modelCatalog, error) {
	models := make(modelCatalog)
	var errs []string

	endpoints := []struct {
		path   string
		parser func([]byte, modelCatalog) error
	}{
		{path: "/api/tags", parser: parseOllamaModelCatalog},
		{path: "/api/models", parser: parseOpenAIModelCatalog},
		{path: "/v1/models", parser: parseOpenAIModelCatalog},
	}

	for _, endpoint := range endpoints {
		req, err := http.NewRequest(http.MethodGet, buildTargetURL(baseURL, endpoint.path), nil)
		if err != nil {
			errs = append(errs, err.Error())
			continue
		}
		for key, value := range authHeaders {
			req.Header.Set(key, value)
		}

		resp, err := client.Do(req)
		if err != nil {
			errs = append(errs, err.Error())
			continue
		}

		body, readErr := io.ReadAll(resp.Body)
		resp.Body.Close()
		if readErr != nil {
			errs = append(errs, readErr.Error())
			continue
		}
		if resp.StatusCode != http.StatusOK {
			errs = append(errs, fmt.Sprintf("%s -> %d", endpoint.path, resp.StatusCode))
			continue
		}
		if err := endpoint.parser(body, models); err != nil {
			errs = append(errs, err.Error())
		}
	}

	if len(models) == 0 {
		return nil, fmt.Errorf("no models discovered from backend catalog endpoints: %s", strings.Join(errs, "; "))
	}

	return models, nil
}

func parseOllamaModelCatalog(body []byte, models modelCatalog) error {
	var payload struct {
		Models []struct {
			Name  string `json:"name"`
			Model string `json:"model"`
		} `json:"models"`
	}

	if err := json.Unmarshal(body, &payload); err != nil {
		return err
	}

	for _, model := range payload.Models {
		if model.Name != "" {
			models[model.Name] = struct{}{}
		}
		if model.Model != "" {
			models[model.Model] = struct{}{}
		}
	}

	return nil
}

func parseOpenAIModelCatalog(body []byte, models modelCatalog) error {
	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}

	if err := json.Unmarshal(body, &payload); err != nil {
		return err
	}

	for _, model := range payload.Data {
		if model.ID != "" {
			models[model.ID] = struct{}{}
		}
	}

	return nil
}

func buildTargetURL(baseURL *url.URL, endpointPath string) string {
	base := strings.TrimSuffix(baseURL.String(), "/")
	basePath := strings.TrimSuffix(baseURL.Path, "/")
	if basePath == "" {
		return base + endpointPath
	}
	return strings.TrimSuffix(base, basePath) + basePath + endpointPath
}

func requestMayContainModel(method, path string) bool {
	if method != http.MethodPost && method != http.MethodDelete {
		return false
	}

	return strings.HasSuffix(path, "/api/run") ||
		strings.HasSuffix(path, "/api/chat") ||
		strings.HasSuffix(path, "/api/chat/completions") ||
		strings.HasSuffix(path, "/api/generate") ||
		strings.HasSuffix(path, "/api/embeddings") ||
		strings.HasSuffix(path, "/api/message") ||
		strings.HasSuffix(path, "/api/v1/messages") ||
		strings.HasSuffix(path, "/api/delete") ||
		strings.HasSuffix(path, "/api/show") ||
		strings.HasSuffix(path, "/v1/chat/completions") ||
		strings.HasSuffix(path, "/v1/completions") ||
		strings.HasSuffix(path, "/v1/embeddings") ||
		strings.HasSuffix(path, "/v1/responses") ||
		strings.HasSuffix(path, "/messages")
}

func shouldAttemptOllamaPull(path string) bool {
	return strings.HasSuffix(path, "/api/run") || strings.HasSuffix(path, "/api/generate")
}

func extractModelName(body []byte) (string, error) {
	var payload map[string]interface{}
	if err := json.Unmarshal(body, &payload); err != nil {
		return "", err
	}

	if model, ok := payload["model"].(string); ok && model != "" {
		return model, nil
	}
	if name, ok := payload["name"].(string); ok && name != "" {
		return name, nil
	}

	return "", nil
}

func rewriteModelNameInBody(body []byte, modelName string) ([]byte, error) {
	var payload map[string]interface{}
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, err
	}

	if _, ok := payload["model"].(string); ok {
		payload["model"] = modelName
	}
	if _, ok := payload["name"].(string); ok {
		payload["name"] = modelName
	}

	return json.Marshal(payload)
}

func isModelNotFoundResponse(statusCode int, body []byte) bool {
	if statusCode != http.StatusBadRequest && statusCode != http.StatusNotFound {
		return false
	}

	var payload map[string]interface{}
	if err := json.Unmarshal(body, &payload); err != nil {
		return false
	}

	message := strings.ToLower(extractErrorMessage(payload))
	if message == "" {
		return false
	}

	return strings.Contains(message, "model not found") ||
		strings.Contains(message, "unknown model") ||
		strings.Contains(message, "does not exist") ||
		(strings.Contains(message, "model") && strings.Contains(message, "not found")) ||
		strings.Contains(message, "no model")
}

func extractErrorMessage(payload map[string]interface{}) string {
	if msg, ok := payload["error"].(string); ok {
		return msg
	}
	if errObj, ok := payload["error"].(map[string]interface{}); ok {
		if msg, ok := errObj["message"].(string); ok {
			return msg
		}
		if code, ok := errObj["code"].(string); ok {
			return code
		}
	}
	if msg, ok := payload["message"].(string); ok {
		return msg
	}

	return ""
}

func modelCatalogAuthHeaders(headers http.Header) map[string]string {
	authHeaders := make(map[string]string)

	if auth := headers.Get("Authorization"); auth != "" {
		authHeaders["Authorization"] = auth
	}
	if apiKey := headers.Get("x-api-key"); apiKey != "" {
		authHeaders["x-api-key"] = apiKey
	}

	return authHeaders
}

func retryRequest(client *http.Client, req *http.Request, body []byte) (*http.Response, error) {
	retryReq, err := http.NewRequest(req.Method, req.URL.String(), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}

	for key, vals := range req.Header {
		retryReq.Header[key] = vals
	}
	retryReq.ContentLength = int64(len(body))
	retryReq.Header.Set("Content-Length", fmt.Sprintf("%d", len(body)))

	return client.Do(retryReq)
}

func pullModel(client *http.Client, req *http.Request, modelName string) error {
	pullBody := map[string]interface{}{"name": modelName}
	pullJSON, _ := json.Marshal(pullBody)

	pullReq, err := http.NewRequest(http.MethodPost, fmt.Sprintf("%s://%s/api/pull", req.URL.Scheme, req.URL.Host), bytes.NewReader(pullJSON))
	if err != nil {
		return err
	}

	pullReq.Header.Set("Content-Type", "application/json")
	if auth := req.Header.Get("Authorization"); auth != "" {
		pullReq.Header.Set("Authorization", auth)
	}

	pullResp, err := client.Do(pullReq)
	if err != nil {
		return err
	}
	defer pullResp.Body.Close()

	if pullResp.StatusCode != http.StatusOK {
		pullRespBody, _ := io.ReadAll(pullResp.Body)
		return fmt.Errorf("pull request failed with status %d: %s", pullResp.StatusCode, string(pullRespBody))
	}

	_, err = io.Copy(io.Discard, pullResp.Body)
	return err
}
