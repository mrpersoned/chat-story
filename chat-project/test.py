
nums = [2,5,1,3,4,7]  



def my_function(nums):
    new_list = []
    half = len(nums) //2    
    n = 0
    list_one = nums[:half]
    list_two = nums[half:]
    print(list_one)
    print(list_two)
    for i in range(half):
        new_list = new_list + [list_one[n]]
        new_list = new_list + [list_two[n]]
        n = n+1
    return new_list

if __name__ == "__main__":
    print(my_function(nums))