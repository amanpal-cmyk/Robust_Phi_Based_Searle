document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const imagePreview = document.getElementById('image-preview');
    const uploadPlaceholder = document.getElementById('upload-placeholder');
    const queryInput = document.getElementById('query-input');
    const modelSelect = document.getElementById('model-select');
    const searchBtn = document.getElementById('search-btn');
    const inputPage = document.getElementById('input-page');
    const resultsPage = document.getElementById('results-page');
    const backBtn = document.getElementById('back-btn');
    const resultsGrid = document.getElementById('results-grid');
    const btnText = searchBtn.querySelector('.btn-text');
    const loader = searchBtn.querySelector('.loader');

    let selectedFile = null;

    // Drag and Drop Events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    });

    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files && files[0]) {
            selectedFile = files[0];
            
            // Validate it's an image
            if (!selectedFile.type.startsWith('image/')) {
                alert('Please upload an image file.');
                return;
            }

            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                imagePreview.classList.remove('hidden');
                uploadPlaceholder.classList.add('hidden');
            };
            reader.readAsDataURL(selectedFile);
            checkInputs();
        }
    }

    // Input Validation
    queryInput.addEventListener('input', checkInputs);

    function checkInputs() {
        if (selectedFile && queryInput.value.trim() !== '') {
            searchBtn.disabled = false;
        } else {
            searchBtn.disabled = true;
        }
    }

    // Search Action
    searchBtn.addEventListener('click', async () => {
        if (!selectedFile || queryInput.value.trim() === '') return;

        // UI Loading State
        btnText.classList.add('hidden');
        loader.classList.remove('hidden');
        searchBtn.disabled = true;

        const formData = new FormData();
        formData.append('image', selectedFile);
        formData.append('query', queryInput.value.trim());
        formData.append('model_choice', modelSelect.value);

        try {
            const response = await fetch('/api/retrieve', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.error || 'Failed to retrieve images');
            }

            const data = await response.json();
            displayResults(data.results);
            
            // Switch pages
            inputPage.classList.remove('active');
            resultsPage.classList.add('active');

        } catch (error) {
            alert('Error: ' + error.message);
            console.error(error);
        } finally {
            // Reset UI
            btnText.classList.remove('hidden');
            loader.classList.add('hidden');
            searchBtn.disabled = false;
        }
    });

    // Display Results
    function displayResults(results) {
        resultsGrid.innerHTML = '';
        
        if (results.length === 0) {
            resultsGrid.innerHTML = '<p>No results found.</p>';
            return;
        }

        results.forEach((item, index) => {
            const card = document.createElement('div');
            card.className = 'result-card';
            card.style.animationDelay = `${index * 0.05}s`;
            card.style.animation = 'fadeInDown 0.5s ease-out forwards';
            card.style.opacity = '0';
            
            const img = document.createElement('img');
            img.src = item.image;
            img.className = 'result-image';
            img.alt = 'Retrieved result';
            img.loading = 'lazy'; // Lazy load images
            
            const score = document.createElement('div');
            score.className = 'result-score';
            score.textContent = item.score.toFixed(2);
            
            card.appendChild(img);
            card.appendChild(score);
            resultsGrid.appendChild(card);
        });
    }

    // Back Action
    backBtn.addEventListener('click', () => {
        resultsPage.classList.remove('active');
        inputPage.classList.add('active');
    });
});
