from langchain_text_splitters import RecursiveCharacterTextSplitter , Language
 

text = """
/* 
   Multi-line comment:
   This program asks the user for two integers,
   calculates their sum, and prints the result.
*/

#include <iostream>

int main() {
    // Single-line comment: Declare variables to store the inputs
    int first_number = 0;
    int second_number = 0;
    int sum = 0;

    // Prompt the user for the first number
    std::cout << "Enter the first integer: ";
    std::cin >> first_number;

    // Prompt the user for the second number
    std::cout << "Enter the second integer: ";
    std::cin >> second_number; // Inline comments can also go here

    // Perform the addition operation
    sum = first_number + second_number;

    // Print the final calculated result to the console
    std::cout << "The sum of " << first_number << " and " << second_number << " is: " << sum << std::endl;

    return 0; // Indicate successful execution of the program
}
"""

# Init Splitter---
splitter = RecursiveCharacterTextSplitter.from_language(\
    language= Language.CPP,
    chunk_size=200,
    chunk_overlap=0
)

# perform the split---
chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[2])


