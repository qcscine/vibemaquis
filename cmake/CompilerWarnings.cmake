# Apply a portable, high-signal warning baseline to targets created after this
# function is called. Keep these flags private to this build: installed users of
# vibemaquis must not inherit the project's warning policy.
function(vm_enable_project_warnings)
    if(MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/W4>)
        if(VM_WARNINGS_AS_ERRORS)
            add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/WX>)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_compile_options(
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wpedantic>
        )
        if(VM_WARNINGS_AS_ERRORS)
            add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-Werror>)
        endif()
    else()
        message(WARNING
            "No warning baseline is configured for ${CMAKE_CXX_COMPILER_ID}; "
            "VM_WARNINGS_AS_ERRORS has no effect"
        )
    endif()
endfunction()
