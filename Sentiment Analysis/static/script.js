// GET HTML ELEMENTS

const reviewInput = document.querySelector("#review");
const reviewForm = document.querySelector("form");


// PREVENT EMPTY REVIEW

reviewForm.addEventListener("submit", function (event) {

    if (reviewInput.value.trim() === "") {

        event.preventDefault();

        alert("Please enter a valid review!");

        return;
    }

    // SHOW ANALYZING MESSAGE

    const button = reviewForm.querySelector("button");

    button.textContent = "Analyzing...";
    button.disabled = true;

});