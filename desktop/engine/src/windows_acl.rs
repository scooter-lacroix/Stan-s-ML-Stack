//! Read native security records without using pointers embedded in those records.
pub(crate) mod record;

use std::{
    fs::File,
    io,
    mem::size_of,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    ptr::null_mut,
};
use windows_sys::Win32::{
    Security::{
        GetKernelObjectSecurity, GetTokenInformation, TokenUser, DACL_SECURITY_INFORMATION,
        OWNER_SECURITY_INFORMATION, PSID, SECURITY_MAX_SID_SIZE, TOKEN_QUERY, TOKEN_USER,
    },
    System::Threading::{GetCurrentProcess, OpenProcessToken},
};

#[repr(C, align(8))]
pub(crate) struct DescriptorBuffer<const N: usize>([u8; N]);

impl<const N: usize> DescriptorBuffer<N> {
    pub(crate) fn new() -> Self {
        Self([0; N])
    }

    pub(crate) fn read(&mut self, file: &File) -> io::Result<&[u8]> {
        let mut needed = 0;
        // SAFETY: live handle and aligned writable storage of the supplied
        // size. The API guarantees self-relative bytes on success.
        let result = unsafe {
            GetKernelObjectSecurity(
                file.as_raw_handle(),
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                self.0.as_mut_ptr().cast(),
                u32::try_from(N).map_err(|_| bad_record())?,
                &mut needed,
            )
        };
        if result == 0 {
            return Err(io::Error::last_os_error());
        }
        self.0.get(..needed as usize).ok_or_else(bad_record)
    }
}

fn bad_record() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

const TOKEN_BUFFER_BYTES: usize = 128;
const MAX_SID_BYTES: usize = SECURITY_MAX_SID_SIZE as usize;
const _: () = assert!(size_of::<TOKEN_USER>() + MAX_SID_BYTES <= TOKEN_BUFFER_BYTES);

pub(crate) struct CurrentUser {
    sid: DescriptorBuffer<MAX_SID_BYTES>,
    len: usize,
}

impl CurrentUser {
    pub(crate) fn query() -> io::Result<Self> {
        let mut token = null_mut();
        // SAFETY: current process pseudohandle; the successful output is an
        // owned TOKEN_QUERY handle. No elevation or impersonation.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: OpenProcessToken succeeded and transferred ownership.
        let token = unsafe { OwnedHandle::from_raw_handle(token) };
        let mut token_data = DescriptorBuffer::<TOKEN_BUFFER_BYTES>::new();
        let mut needed = 0;
        // SAFETY: real token and writable aligned buffer. TOKEN_USER and
        // its maximum 68-byte SID fit in this single allocation.
        if unsafe {
            GetTokenInformation(
                token.as_raw_handle(),
                TokenUser,
                token_data.0.as_mut_ptr().cast(),
                token_data.0.len() as u32,
                &mut needed,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        let header_size = size_of::<TOKEN_USER>();
        let data = token_data.0.get(..needed as usize).ok_or_else(bad_record)?;
        if data.len() < header_size {
            return Err(bad_record());
        }
        // SAFETY: the successful query filled at least TOKEN_USER bytes in
        // known aligned storage. Copy out the stored address only; never
        // dereference it. Prove its SID fits in these returned bytes.
        let address = unsafe { data.as_ptr().cast::<TOKEN_USER>().read().User.Sid.addr() };
        let range = record::token_sid_range(data, address, data.as_ptr().addr(), header_size)
            .ok_or_else(bad_record)?;
        let verified = &data[range];
        let mut sid = DescriptorBuffer::new();
        sid.0
            .get_mut(..verified.len())
            .ok_or_else(bad_record)?
            .copy_from_slice(verified);
        Ok(Self {
            sid,
            len: verified.len(),
        })
    }

    pub(crate) fn sid_bytes(&self) -> &[u8] {
        &self.sid.0[..self.len]
    }

    pub(crate) fn sid(&self) -> PSID {
        // The Windows creation APIs use PSID for this input, without writing
        // to it. Derive the pointer from the proven portion we own, not from
        // the address returned by the token API.
        self.sid_bytes().as_ptr().cast_mut().cast()
    }
}
